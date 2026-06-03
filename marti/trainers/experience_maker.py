import time
from abc import ABC
from copy import deepcopy
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import ray
import torch
import torch.nn as nn
from tqdm import tqdm

from marti.models.actor import Actor
from marti.models.model_utils import compute_approx_kl, compute_reward, masked_mean, unpacking_samples
from marti.helpers.logging import init_logger
from marti.helpers.common import to, pin_memory
from marti.worlds.base_world import Samples

logger = init_logger(__name__)

@dataclass
class Experience:
    """Experience is a batch of data.
    These data should have the the sequence length and number of actions.
    Left padding for sequences is applied.

    Shapes of each tensor:
    sequences: (B, S)
    action_log_probs: (B, A)
    values: (B, A)
    returns: (B, A)
    advantages: (B, A)
    attention_mask: (B, S)
    action_mask: (B, A)
    kl: (B, A)

    "A" is the number of actions.
    """

    sequences: torch.Tensor
    action_log_probs: torch.Tensor
    base_action_log_probs: torch.Tensor
    values: torch.Tensor
    returns: Optional[torch.Tensor]
    advantages: Optional[torch.Tensor]
    attention_mask: Optional[torch.LongTensor]
    action_mask: Optional[torch.BoolTensor]
    info: Optional[dict]
    kl: Optional[torch.Tensor] = None

    @torch.no_grad()
    def to_device(self, device: torch.device) -> None:
        self.sequences = to(self.sequences, device)
        self.action_log_probs = to(self.action_log_probs, device)
        if self.base_action_log_probs is not None:
            self.base_action_log_probs = to(self.base_action_log_probs, device)
        self.returns = to(self.returns, device)
        self.advantages = to(self.advantages, device)
        if self.values is not None:
            self.values = to(self.values, device)
        if self.attention_mask is not None:
            self.attention_mask = self.attention_mask.to(device)
        if self.action_mask is not None:
            self.action_mask = self.action_mask.to(device)

    def pin_memory(self):
        self.sequences = pin_memory(self.sequences)
        self.action_log_probs = pin_memory(self.action_log_probs)
        if self.base_action_log_probs is not None:
            self.base_action_log_probs = pin_memory(self.base_action_log_probs)
        self.returns = pin_memory(self.returns)
        self.advantages = pin_memory(self.advantages)
        if self.values is not None:
            self.values = pin_memory(self.values)
        if self.attention_mask is not None:
            self.attention_mask = self.attention_mask.pin_memory()
        if self.action_mask is not None:
            self.action_mask = self.action_mask.pin_memory()
        return self

class ExperienceMaker(ABC):
    """
    Remote experience maker.
    """
    def __init__(
        self,
        actor: Actor,
        critic: nn.Module,
        reward_model: nn.Module,
        initial_model: Actor,
        prompt_max_len: int,
        kl_controller,
        strategy=None,
        remote_rm_url: str = None,
        packing_samples=False
    ) -> None:
        super().__init__()
        self.actor = actor
        self.critic = critic
        self.reward_model = reward_model
        self.remote_rm_url = remote_rm_url
        self.initial_model = initial_model
        self.prompt_max_len = prompt_max_len
        self.kl_ctl = kl_controller
        self.strategy = strategy
        self.perf_stats = None
        self.advantage_estimator = strategy.args.advantage_estimator

        self.packing_samples = packing_samples

    @torch.no_grad()
    def make_experience_list(self, all_samples: List[Samples], **generate_kwargs) -> List[Experience]:
        """
        Make a list of experience with the micro_rollout_batch_size.

        This method will first calculate the response sequences and rewards for the given prompts.
        Then, if we need certain processing for the rewards or do certain filtering, we can process the rollout as a whole.
        After that, we will calculate the advantages and returns for each experience.
        """
        if self.strategy.args.perf:
            self.perf_stats = {
                "generate_time": 0,
                "actor_value_rm_time": 0,
                "wait_time": 0,
            }

        args = self.strategy.args
        experiences = []
        # get base/ref/actor log_prob & kl
        for samples in tqdm(
            all_samples,
            desc="make_experience",
            disable=not self.strategy.is_rank_0(),
        ):
            experiences.append(self.make_experience(samples))

        experiences, rewards = self.process_experiences(experiences)

        # calculate return and advantages
        for experience, reward in zip(experiences, rewards):
            num_actions = experience.info["num_actions"]

            reward = compute_reward(
                reward,
                self.kl_ctl.value,
                experience.kl,
                action_mask=experience.action_mask,
                num_actions=num_actions,
                reward_clip_range=args.reward_clip_range,
            )

            if self.advantage_estimator == "gae":
                experience.advantages, experience.returns = self.get_advantages_and_returns(
                    experience.values,
                    reward,
                    experience.action_mask,
                    generate_kwargs["gamma"],
                    generate_kwargs["lambd"],
                )
            elif self.advantage_estimator in ["reinforce", "reinforce_baseline", "rloo", "group_norm"]:
                experience.returns = self.get_cumulative_returns(
                    reward,
                    experience.action_mask,
                    generate_kwargs["gamma"],
                )
                experience.advantages = deepcopy(experience.returns)
            elif self.advantage_estimator == "reinforce_star":
                # REINFORCE*: use pre-computed hierarchical advantages as the reward signal
                # at the last action token. KL penalty is already included in
                # `reward` from compute_reward(). Then cumulative returns give
                # the correct per-token advantage:
                #   advantage(t) = reinforce_star_adv * gamma^(T-1-t) + sum of KL terms
                hier_adv = experience.info["reinforce_star_advantage"]
                num_actions = experience.info["num_actions"]

                # Build reward tensor with hierarchical advantage at last action position
                if isinstance(num_actions, torch.Tensor):
                    # packing mode: list of per-sample num_actions
                    hier_reward = []
                    for i, r in enumerate(hier_adv):
                        na = num_actions[i] if isinstance(num_actions, list) else num_actions[i].item()
                        r_tensor = torch.zeros(na, device=r.device)
                        r_tensor[-1] = r
                        hier_reward.append(r_tensor)
                else:
                    # non-packing mode: (B, A) tensor
                    hier_reward = torch.zeros_like(reward)
                    hier_reward[:, num_actions - 1] = hier_adv

                experience.returns = self.get_cumulative_returns(
                    hier_reward,
                    experience.action_mask,
                    generate_kwargs["gamma"],
                )
                experience.advantages = deepcopy(experience.returns)
            else: # ctde
                raise Exception(f"Unkown advantage_estimator {self.advantage_estimator}")

            # calculate the return info.
            if not getattr(self, "packing_samples", False):
                return_sums = reward.sum(dim=-1)
            else:
                return_sums = torch.tensor(
                    [each_reward.sum() for each_reward in reward], device=torch.cuda.current_device()
                )
            experience.info["return"] = return_sums
            # remove unnecessary info
            experience.kl = None
            del experience.info["num_actions"]

        if self.critic is not None:
            for experience in experiences:
                # send experience to critic
                experience_cpu = deepcopy(experience)
                experience_cpu.to_device("cpu")
                self._ref = self.critic.append.remote(experience_cpu)

        return experiences

    @torch.no_grad()
    def process_experiences(self, experiences: List[Experience]) -> Tuple[List[Experience], List[torch.Tensor]]:
        """
        Process experiences, this can be used to filter out some experiences or do some processing on the rewards.

        Output:
        - experiences: List of Experience
        - rewards: List of rewards
        """
        args = self.strategy.args
        # reward shaping for RLOO
        if args.advantage_estimator == "rloo":
            rewards = torch.cat([experience.info["reward"] for experience in experiences])
            rewards = rewards.reshape(-1, args.n_samples_per_prompt)
            baseline = (rewards.sum(-1, keepdim=True) - rewards) / (args.n_samples_per_prompt - 1)
            rewards = rewards - baseline
            rewards = rewards.flatten().chunk(len(experiences))
            return experiences, rewards
        elif args.advantage_estimator == "reinforce_baseline":
            # REINFORCE++-baseline removed the / std and K3 kl loss in GRPO.
            # `/ std` is not needed in RL variance reduction theory, and `k3 KL` has a larger variance than `k1 KL` under a categorical distribution.
            rewards = torch.cat([experience.info["reward"] for experience in experiences])
            rewards = rewards.reshape(-1, args.n_samples_per_prompt).to(device="cuda")
            rewards = rewards - rewards.mean(-1, keepdim=True)
            rewards = rewards.reshape(-1).to(device="cpu").chunk(len(experiences))
            return experiences, rewards
        elif args.advantage_estimator == "group_norm":
            rewards = torch.cat([experience.info["reward"] for experience in experiences])
            rewards = rewards.reshape(-1, args.n_samples_per_prompt).to(device="cuda")
            rewards = (rewards - rewards.mean(-1, keepdim=True)) / (rewards.std(-1, keepdim=True) + 1e-9)
            rewards = rewards.reshape(-1).to(device="cpu").chunk(len(experiences))
            return experiences, rewards        # default rewards

        elif args.advantage_estimator == "reinforce_star":
            # REINFORCE*: Three-level hierarchical advantage
            #   Level 3 (Response): compare k samples within same (task, agent)
            #   Level 2 (Agent):    compare n agents on same task (requires cross-agent mean)
            #   Level 1 (Task):     compare m tasks for same agent
            #
            # Final advantage = adv_resp + adv_agent + adv_task
            #
            # Special cases:
            #   n=1, k=1, m>1 → REINFORCE++ (only task-level)
            #   m=1, n=1, k>1 → GRPO (only response-level)

            all_rewards = torch.cat([exp.info["reward"] for exp in experiences])
            device = "cuda"
            all_rewards = all_rewards.to(device)

            # Collect task_ids from all experiences
            all_task_ids = []
            for exp in experiences:
                if "task_ids" in exp.info:
                    all_task_ids.extend(exp.info["task_ids"])
                else:
                    # Fallback: treat all as same task (GRPO-like)
                    all_task_ids.extend([0] * exp.info["reward"].shape[0])
            all_task_ids = torch.tensor(all_task_ids, device=device)

            # Collect cross-agent mean response advantage per task (if available)
            cross_agent_mean = None
            for exp in experiences:
                if "mean_resp_adv_per_task" in exp.info:
                    cross_agent_mean = exp.info["mean_resp_adv_per_task"].to(device)
                    break  # same for all experiences of this agent

            unique_tasks = torch.unique(all_task_ids)
            m = len(unique_tasks)

            # --- Step 1: Level 3 (Response-level) ---
            # For each task group, compute: adv_resp(s) = r(s) - mean(r) within group
            adv_resp = torch.zeros_like(all_rewards)
            task_mean_adv = torch.zeros(m, device=device)

            for idx, tid in enumerate(unique_tasks):
                mask = (all_task_ids == tid)
                group_rewards = all_rewards[mask]
                group_mean = group_rewards.mean()
                adv_resp[mask] = group_rewards - group_mean
                task_mean_adv[idx] = group_mean

            # --- Step 2: Level 2 (Agent-level) ---
            # For each task: adv_agent(t) = this_agent's mean_resp_adv(t) - cross_agent_mean(t)
            if cross_agent_mean is not None and m > 1:
                adv_agent = task_mean_adv - cross_agent_mean[:m]
            elif m > 1:
                # No cross-agent info (n=1), agent-level is zero
                adv_agent = torch.zeros(m, device=device)
            else:
                adv_agent = torch.zeros(m, device=device)

            # --- Step 3: Level 1 (Task-level) ---
            # For this agent: adv_task(t) = adv_agent(t) - mean_t'(adv_agent(t'))
            # Special case: when n=1 (no cross-agent), use task_mean_adv directly
            # to recover REINFORCE++ behavior: adv_task = mean_reward(t) - mean(mean_rewards)
            if m > 1:
                if cross_agent_mean is not None:
                    # Standard case: task-level from agent-level advantages
                    agent_mean = adv_agent.mean()
                    adv_task = adv_agent - agent_mean
                else:
                    # Fallback (n=1): task-level from raw task means (REINFORCE++)
                    task_mean = task_mean_adv.mean()
                    adv_task = task_mean_adv - task_mean
            else:
                adv_task = torch.zeros(m, device=device)

            # --- Combine all three levels ---
            final_adv = torch.zeros_like(all_rewards)
            for idx in range(m):
                mask = (all_task_ids == unique_tasks[idx])
                # adv_resp is per-sample, adv_agent and adv_task are per-task (broadcast to all samples in group)
                final_adv[mask] = adv_resp[mask] + adv_agent[idx] + adv_task[idx]

            # Store REINFORCE* advantages for direct use in make_experience_list()
            offset = 0
            for exp in experiences:
                n = exp.info["reward"].shape[0]
                exp.info["reinforce_star_advantage"] = final_adv[offset:offset + n]
                offset += n

            # Return raw rewards for KL adjustment and logging
            return experiences, [exp.info["reward"] for exp in experiences]

        return experiences, [experience.info["reward"] for experience in experiences]

    @torch.no_grad()
    def get_advantages_and_returns(
        self,
        values: torch.Tensor,
        rewards: torch.Tensor,
        action_mask: torch.Tensor,
        gamma: float,
        lambd: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Function that computes advantages and returns from rewards and values.
        Calculated as in the original PPO paper: https://arxiv.org/abs/1707.06347
        Note that rewards may include a KL divergence loss term.

        Advantages looks like this:
        Adv1 =  R1 + γ * λ * R2     + γ^2 * λ^2 * R3       + ...
              - V1 + γ * (1 - λ) V2 + γ^2 * λ * (1 - λ) V3 + ...

        Returns looks like this:
        Ret1 =  R1 + γ * λ * R2     + γ^2 * λ^2 * R3       + ...
                   + γ * (1 - λ) V2 + γ^2 * λ * (1 - λ) V3 + ...

        Input:
        - values: Tensor of shape (batch_size, response_size)
        - rewards: Tensor of shape (batch_size, response_size)

        Output:
        - advantages: Tensor of shape (batch_size, response_size)
        - returns: Tensor of shape (batch_size, response_size)
        """
        if isinstance(values, list):
            # packing samples
            # TODO: this is slow...
            advantages = []
            returns = []
            for v, r in zip(values, rewards):
                adv, ret = self.get_advantages_and_returns(v.unsqueeze(0), r.unsqueeze(0), action_mask, gamma, lambd)
                advantages.append(adv.squeeze(0))
                returns.append(ret.squeeze(0))
            return advantages, returns

        lastgaelam = 0
        advantages_reversed = []
        response_length = rewards.size(1)

        # Mask invalid responses
        if action_mask is not None:
            values = action_mask * values
            rewards = action_mask * rewards

        for t in reversed(range(response_length)):
            nextvalues = values[:, t + 1] if t < response_length - 1 else 0.0
            delta = rewards[:, t] + gamma * nextvalues - values[:, t]
            lastgaelam = delta + gamma * lambd * lastgaelam
            advantages_reversed.append(lastgaelam)
        advantages = torch.stack(advantages_reversed[::-1], dim=1)
        returns = advantages + values
        return advantages.detach(), returns

    @torch.no_grad()
    def get_cumulative_returns(
        self,
        rewards: torch.Tensor,
        action_mask: torch.Tensor,
        gamma: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Function that computes advantages and returns from rewards using REINFORCE.
        REINFORCE uses cumulative returns without the GAE (Generalized Advantage Estimation).

        Input:
        - rewards: Tensor of shape (batch_size, response_size)
        - action_mask: Tensor of shape (batch_size, response_size), binary mask
        - gamma: discount factor

        Output:
        - returns: Tensor of shape (batch_size, response_size)
        """

        if isinstance(rewards, list):
            # packing samples
            # TODO: this is slow...
            returns = []
            for r in rewards:
                ret = self.get_cumulative_returns(r.unsqueeze(0), action_mask, gamma)
                returns.append(ret.squeeze(0))
            return returns

        response_length = rewards.size(1)
        returns = torch.zeros_like(rewards)
        cumulative_return = torch.zeros(rewards.size(0), device=rewards.device)

        # Mask invalid responses if action_mask is provided
        if action_mask is not None:
            rewards = action_mask * rewards

        # Calculate returns by accumulating discounted rewards
        for t in reversed(range(response_length)):
            cumulative_return = rewards[:, t] + gamma * cumulative_return
            returns[:, t] = cumulative_return

        return returns

    @torch.no_grad()
    def make_experience(self, samples: Samples) -> Experience:
        """
        Turn samples into experience by calculating logprobs, values, rewards, and kl divergence.
        """
        self.actor.eval()
        device = torch.cuda.current_device()

        samples.to_device(device)
        
        # extract values from samples
        sequences = samples.sequences
        attention_mask = samples.attention_mask
        action_mask = samples.action_mask
        num_actions = samples.num_actions
        packed_seq_lens = samples.packed_seq_lens

        start = time.time()
        sequences_cpu, attention_mask_cpu = (
            sequences.to("cpu"),
            attention_mask.to("cpu"),
        )

        # init log probs
        base_action_log_probs_ref = self.initial_model.forward.remote(
            sequences_cpu, num_actions, attention_mask_cpu, packed_seq_lens=packed_seq_lens
        )

        # values
        if self.critic is not None:
            value_ref = self.critic.forward.remote(
                sequences_cpu, num_actions, attention_mask_cpu, packed_seq_lens=packed_seq_lens
            )
            # avoid CUDA OOM when colocate models
            if self.strategy.args.colocate_critic_reward or self.strategy.args.colocate_all_models:
                ray.get([value_ref])
                ray.get([self.critic.empty_cache.remote()])
        else:
            value_ref = ray.put(None)

        if self.strategy.args.colocate_actor_ref or self.strategy.args.colocate_all_models:
            ray.get([base_action_log_probs_ref])
            ray.get([self.initial_model.empty_cache.remote()])

        # log probs
        action_log_probs = self.actor(sequences, num_actions, attention_mask, packed_seq_lens=packed_seq_lens)
        actor_value_rm_time = time.time() - start

        # wait initial/critic/reward model done
        start = time.time()
        # ref_values = ray.get([base_action_log_probs_ref, value_ref] + r_refs)
        ref_values = ray.get([base_action_log_probs_ref, value_ref])
        wait_time = time.time() - start

        # base_action_log_probs, value, rewards = ref_values[0], ref_values[1], ref_values[2:]
        base_action_log_probs, value = ref_values[0], ref_values[1]
        base_action_log_probs = base_action_log_probs.to(device)
        if value is not None:
            value = value.to(device)
        # rewards = [r.to(device) for r in rewards]
        # r = self.reward_fn(rewards) if len(rewards) > 0 else rewards[0]
        r = samples.labels

        # avoid CUDA OOM when colocate models
        # if (self.strategy.args.colocate_critic_reward or self.strategy.args.colocate_all_models) and not self.remote_rm_url:
        #     ray.get([self.reward_model[0].empty_cache.remote()])

        if self.strategy.args.colocate_actor_ref or self.strategy.args.colocate_all_models:
            torch.cuda.empty_cache()

        # TODO: Only keep kl info while not use kl loss
        # The kl is added into rewards with kl_coef
        if (self.initial_model is not None) and (not self.strategy.args.use_kl_loss):
            kl = compute_approx_kl(
                action_log_probs,
                base_action_log_probs,
                action_mask=action_mask,
                use_kl_estimator_k3=self.strategy.args.use_kl_estimator_k3,
            )
        else:
            kl = torch.zeros_like(action_log_probs, dtype=action_log_probs.dtype, device=device)

        if not self.packing_samples:
            kl_mean = masked_mean(kl, action_mask, dim=-1)
        else:
            # convert tensor into list of tensors so that it's easier to manipulate
            # within dataset.
            sequences = unpacking_samples(sequences, packed_seq_lens)
            attention_mask = None
            action_log_probs = unpacking_samples(action_log_probs, num_actions)
            if value is not None:
                value = unpacking_samples(value, num_actions)
            if base_action_log_probs is not None:
                base_action_log_probs = unpacking_samples(base_action_log_probs, num_actions)
            kl = unpacking_samples(kl, num_actions)
            kl_mean = torch.tensor([each_kl.mean() for each_kl in kl], device=device)

        if not self.strategy.args.use_kl_loss:
            base_action_log_probs = None

        info = {
            "kl": kl_mean,
            "reward": r,
            "response_length": samples.response_length,
            "total_length": samples.total_length,
            "num_actions": num_actions,
        }

        # Pass hierarchical advantage metadata
        if samples.task_ids is not None:
            info["task_ids"] = samples.task_ids
        if samples.mean_resp_adv_per_task is not None:
            info["mean_resp_adv_per_task"] = samples.mean_resp_adv_per_task

        if self.strategy.args.perf:
            self.perf_stats["actor_value_rm_time"] += actor_value_rm_time
            self.perf_stats["wait_time"] += wait_time

        experience = Experience(
            sequences,
            action_log_probs,
            base_action_log_probs,
            value,
            None,
            None,
            attention_mask,
            action_mask,
            info,
            kl,
        )

        self.actor.train()  # reset model state
        return experience

    def flush(self):
        "Ensure all experience has been send to critic"
        if self.critic is not None:
            ray.get(self._ref)
            self._ref = None
