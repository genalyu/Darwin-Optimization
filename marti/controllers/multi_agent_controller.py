from time import perf_counter
from marti.capo import population_layout, trajectories, shard_batches
import ray
import torch
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from ray.util.placement_group import placement_group

from marti.models.vllm.engine import create_vllm_engines
from marti.models.ray_launcher import PPORayActorGroup, ReferenceModelRayActor, RewardModelRayActor
from marti.trainers.ppo.actor import ActorModelRayActor
from marti.trainers.ppo.critic import CriticModelRayActor
from marti.trainers.ppo.prime import PrimeModelRayActor
from marti.trainers.ppo.saliency import SaliencyModelRayActor
from marti.helpers.common import get_tokenizer
from marti.helpers.distributed.distributed_sampler import ResumableRandomSampler
from marti.worlds.multi_agent_world import MultiAgentWorld, Samples
from marti.controllers.base_controller import BaseController, Agent, generate_samples_remote
from marti.evolution.ecosystem import EvolutionaryEcosystem


class MultiAgentController(BaseController):
    def __init__(self, strategy):
        super().__init__(strategy=strategy)

        # Record global seed and set different seed for each agent
        self.global_seed = self.args.seed

    def get_seed(self, num_workers=4):
        agent_seed = self.global_seed
        self.global_seed += num_workers * 10
        return agent_seed

    def build(self):
        self.load_dataset(tokenizer=None)
        # Prepare config for each agent
        self.agent_configs = []
        for agent_dict in self.args.agents:
            for agent_id, agent_config in agent_dict.items():
                self.agent_configs.append([agent_id, agent_config])

        if self.args.agent_workflow in ["multi-agents-debate", "mixture-of-agents", "comas", "parallel"]:
            self.args.credit_model = None
            print("Credit model is not supported for multi-agent workflows. Set Credit model to None.")

        if self.args.credit_model == "prime":
            self.credit_model = self._init_prime()
        elif self.args.credit_model == "saliency":
            self.credit_model = self._init_saliency()
        else:
            self.credit_model = None

        if self.args.credit_pretrain is not None:
            self.shared_tokenizer = get_tokenizer(self.args.credit_pretrain, None, "left", self.strategy, use_fast=not self.args.disable_fast_tokenizer)
        else:
            self.shared_tokenizer = None

        self.agent_list = (
            self._init_populations_shared()
            if getattr(self.args, "shared_deepspeed_engines", False)
            else (self._init_agents_parallel() if self.args.parallel_loading else self._init_agents_sequential())
        )

        self.num_agents = len(self.agent_list)

        # create samples maker
        self.world = MultiAgentWorld(strategy=self.strategy, agents=[agent.get_metadata() for agent in self.agent_list], shared_tokenizer=self.shared_tokenizer)

        # Pre-cache per-agent worlds via ray.put() to avoid repeated pickle issues.
        # Tokenizers contain unpicklable function refs, so we pickle once and cache.
        self._cache_per_agent_worlds()

        # Initialize evolutionary ecosystem if enabled
        self.evolution = None
        if getattr(self.args, "evolution_enabled", False):
            # Build populations config from agent configs
            populations_config = self._build_populations_config()
            self.evolution = EvolutionaryEcosystem(
                strategy=self.strategy,
                args=self.args,
                populations_config=populations_config,
                tokenizer=self.shared_tokenizer,
            )
            self.evolution.merger.capture_initial(self.agent_list)
            print(f"[Evolution] Ecosystem initialized with {len(populations_config)} populations")

    def _init_agents_sequential(self):
        agents = []
        for i, (agent_id, agent_config) in enumerate(self.agent_configs):
            # We copy the first agent to others under shared_agents setttings
            if self.args.shared_agents and i > 0:
                agent = agents[0]
            else:
                agent = self._init_agent(agent_id=agent_id,
                                    agent_config=agent_config,
                                    global_config=self.args)
            agents.append(agent)
        return agents

    def _init_agents_parallel(self):
        """Parallelly initialize multiple agents"""
        agent_refs = []
        
        for i, (agent_id, agent_config) in enumerate(self.agent_configs):
            # If shared_agents is enabled and the agent is not the first one, skip initialization.
            if self.args.shared_agents and i > 0:
                continue

            # Create an asynchronous initialization task
            agent_ref = self._init_agent_async.remote(
                self, agent_id, agent_config, self.args
            )
            agent_refs.append(agent_ref)

        # Wait for all agents to complete initialization.
        print(f"Initializing {len(agent_refs)} agents in parallel...")
        agents = ray.get(agent_refs)
        
        # If "shared_agents" is enabled, duplicate the first agent to other locations.
        if self.args.shared_agents:
            first_agent = agents[0]
            agents = [first_agent] * len(self.agent_configs)
        
        print(f"Successfully initialized {len(agents)} agents")
        return agents

    @ray.remote
    def _init_agent_async(self, agent_id, agent_config, global_config):
        """Asynchronous initialization of a single agent's Ray remote function"""
        return self._init_agent(agent_id, agent_config, global_config)

    def _init_prime(self):
        args = self.args
        strategy = self.strategy
        # if colocated, create placement group for actor and ref model explicitly.
        pg = None
        if args.colocate_credit_ref:
            assert (
                args.credit_num_nodes == args.credit_ref_num_nodes and args.credit_num_gpus_per_node == args.credit_ref_num_gpus_per_node
            ), "num_nodes and num_gpus_per_node must be the same when colocate credit and ref model."

            bundles = [
                {
                    "GPU": args.credit_num_gpus_per_node,
                    "CPU": args.credit_num_gpus_per_node
                }
                for _ in range(args.credit_num_nodes)
            ]
            pg = placement_group(bundles, strategy=self.args.pg_strategy)
            ray.get(pg.ready())
        credit_model = PPORayActorGroup(
            args.credit_num_nodes,
            args.credit_num_gpus_per_node,
            PrimeModelRayActor,
            pg=pg,
            num_gpus_per_actor=0.75 if pg else 1,
        )

        credit_ref_model = PPORayActorGroup(
            args.credit_ref_num_nodes,
            args.credit_ref_num_gpus_per_node,
            ReferenceModelRayActor,
            pg=pg,
            num_gpus_per_actor=0.25 if pg else 1,
        )

        refs = credit_ref_model.async_init_model_from_pretrained(
            strategy, args.credit_pretrain)
        ray.get(refs)
        
        refs = credit_model.async_init_model_from_pretrained(
            strategy, args.credit_pretrain, self._max_steps)
        ray.get(refs)

        # init actor and critic mdoel
        refs = credit_model.async_init_credit_trainer(
            credit_ref_model
        )
        ray.get(refs)

        return credit_model

    def _init_saliency(self):
        args = self.args
        strategy = self.strategy
        # if colocated, create placement group for actor and ref model explicitly.
        credit_model = PPORayActorGroup(
            args.credit_num_nodes,
            args.credit_num_gpus_per_node,
            SaliencyModelRayActor,
            num_gpus_per_actor=1,
        )

        refs = credit_model.async_init_model_from_pretrained(
            strategy, args.credit_pretrain, self._max_steps)
        ray.get(refs)

        return credit_model

    def _init_agent(self, agent_id, agent_config, global_config):
        strategy = self.strategy
        print("Create agent for", agent_id, agent_config)

        # Set default parameters
        for key, value in global_config.default_agent.items():
            if key not in agent_config:
                agent_config[key] = value

        print(agent_id, agent_config)
        # Create tokenizer
        tokenizer = get_tokenizer(
            agent_config.pretrain, None, "left", strategy, use_fast=not agent_config.disable_fast_tokenizer)

        generate_kwargs = {
            "do_sample": True,
            "max_new_tokens": agent_config.generate_max_len,
            "max_length": agent_config.max_len,
            "temperature": agent_config.temperature,
            "top_p": agent_config.top_p,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }

        if agent_config.is_tuning:
            # if colocated, create placement group for actor and ref model explicitly.
            pg = None
            if agent_config.colocate_actor_ref or agent_config.colocate_all_models:
                assert (
                    agent_config.actor_num_nodes == agent_config.ref_num_nodes and agent_config.actor_num_gpus_per_node == agent_config.ref_num_gpus_per_node
                ), "num_nodes and num_gpus_per_node must be the same when colocate actor and ref model."

                bundles = [{"GPU": 1, "CPU": 1} for _ in range(agent_config.actor_num_nodes * agent_config.actor_num_gpus_per_node)]
                pg = placement_group(bundles, strategy="PACK")

                ray.get(pg.ready())

            # init vLLM engine for text generation
            vllm_engines = None
            if agent_config.vllm_num_engines is not None and agent_config.vllm_num_engines > 0:
                max_len = agent_config.max_len if agent_config.max_len else agent_config.prompt_max_len + agent_config.generate_max_len
                
                if agent_config.colocate_all_models:
                    assert (
                        agent_config.actor_num_nodes * agent_config.actor_num_gpus_per_node
                        == agent_config.vllm_num_engines * agent_config.vllm_tensor_parallel_size
                    ), (
                        f"actor_num_nodes * actor_num_gpus_per_node must be equal to "
                        f"vllm_num_engines * vllm_tensor_parallel_size, got {agent_config.actor_num_nodes * agent_config.actor_num_gpus_per_node} "
                        f"and {agent_config.vllm_num_engines * agent_config.vllm_tensor_parallel_size}"
                    )

                vllm_engines = create_vllm_engines(
                    agent_config.vllm_num_engines,
                    agent_config.vllm_tensor_parallel_size,
                    agent_config.pretrain,
                    self.get_seed(agent_config.vllm_num_engines),
                    agent_config.enable_prefix_caching,
                    agent_config.enforce_eager,
                    max_len,
                    pg,
                    agent_config.vllm_gpu_memory_utilization,
                    agent_config.vllm_enable_sleep
                )

            actor_model = PPORayActorGroup(
                agent_config.actor_num_nodes,
                agent_config.actor_num_gpus_per_node,
                ActorModelRayActor,
                pg=pg,
                num_gpus_per_actor=0.2 if pg else 1,
            )

            ref_model = PPORayActorGroup(
                agent_config.ref_num_nodes,
                agent_config.ref_num_gpus_per_node,
                ReferenceModelRayActor,
                pg=pg,
                num_gpus_per_actor=0.2 if pg else 1,
            )

            if not agent_config.colocate_all_models:
                pg = None

            if agent_config.critic_pretrain and agent_config.colocate_critic_reward:
                assert (
                    agent_config.critic_num_nodes == agent_config.reward_num_nodes
                    and agent_config.critic_num_gpus_per_node == agent_config.reward_num_gpus_per_node
                ), "num_nodes and num_gpus_per_node must be the same when colocate critic and reward model."


                bundles = [{"GPU": 1, "CPU": 1} for _ in range(agent_config.critic_num_nodes * agent_config.critic_num_gpus_per_node)]
                pg = placement_group(bundles, strategy="PACK")
                ray.get(pg.ready())

            if agent_config.critic_pretrain:
                critic_model = PPORayActorGroup(
                    agent_config.critic_num_nodes,
                    agent_config.critic_num_gpus_per_node,
                    CriticModelRayActor,
                    pg=pg,
                    num_gpus_per_actor=0.2 if pg else 1,
                )
            else:
                critic_model = None

            # multiple reward models
            if agent_config.reward_pretrain is not None:
                reward_pretrains = agent_config.reward_pretrain.split(",")
                reward_models = []
                for _ in reward_pretrains:
                    reward_models.append(
                        PPORayActorGroup(
                            agent_config.reward_num_nodes,
                            agent_config.reward_num_gpus_per_node,
                            RewardModelRayActor,
                            pg=pg,
                            num_gpus_per_actor=0.2 if pg else 1,
                        )
                    )
            else:
                reward_models = None

            if ref_model is not None:
                # init reference/reward/actor model
                refs = ref_model.async_init_model_from_pretrained(
                    strategy, agent_config.pretrain)
                ray.get(refs)

            eos_token_id = agent_config.eos_token_id if agent_config.eos_token_id is not None else tokenizer.eos_token_id
            refs = actor_model.async_init_model_from_pretrained(
                strategy, agent_config.pretrain, self._max_steps, rolename=f"actor_{agent_id}", eos_token_id=eos_token_id)
            ray.get(refs)

            if agent_config.reward_pretrain is not None:
                for reward_model, reward_pretrain in zip(reward_models, reward_pretrains):
                    refs = reward_model.async_init_model_from_pretrained(
                        strategy, reward_pretrain)
                    ray.get(refs)

        if agent_config.is_tuning:
            if agent_config.critic_pretrain:
                # critic scheduler initialization depends on max_step, so we have to init critic after actor
                refs.extend(critic_model.async_init_model_from_pretrained(
                    strategy, agent_config.critic_pretrain, self._max_steps, rolename=f"critic_{agent_id}"))
                ray.get(refs)

            # init actor and critic mdoel
            refs = actor_model.async_init_actor_trainer(
                critic_model, ref_model, reward_models, agent_config.remote_rm_url, vllm_engines=vllm_engines
            )
            ray.get(refs)
        else:
            actor_model = None
            critic_model = None

        agent = Agent(
            agent_id=agent_id,
            agent_config=agent_config,
            vllm_engines=vllm_engines,
            actor_model_group=actor_model,
            critic_model_group=critic_model,
            tokenizer=tokenizer,
            generate_kwargs=generate_kwargs,
            is_reasoning_model=agent_config.is_reasoning_model
        )

        return agent

    def _init_population(self, pop_id, pretrain, agent_configs, global_config):
        """Create one set of shared engines for a population, then lightweight Agent objects.

        Each population gets:
        - 1 DeepSpeed actor engine group (shared across all agents in population)
        - 1 reference model group (shared)
        - 1 vLLM engine (shared)
        - 1 tokenizer (shared)
        - N Agent objects (one per agent, each only stores its own LoRA adapter)

        Training is sequential within a population:
        load_adapter(agent_i) → train → save_adapter → next agent
        """
        # Use first agent's config for shared engine creation
        first_config = agent_configs[0][1]
        for key, value in global_config.default_agent.items():
            if key not in first_config:
                first_config[key] = value

        # 1. Tokenizer (shared)
        tokenizer = get_tokenizer(
            pretrain, None, "left", self.strategy,
            use_fast=not first_config.disable_fast_tokenizer)

        generate_kwargs = {
            "do_sample": True,
            "max_new_tokens": first_config.generate_max_len,
            "max_length": first_config.max_len,
            "temperature": first_config.temperature,
            "eval_temperature": first_config.eval_temperature,
            "top_p": first_config.top_p,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }

        # 2. Placement group (shared across actor + ref + vllm)
        pg = None
        if first_config.colocate_actor_ref or first_config.colocate_all_models:
            bundles = [{"GPU": 1, "CPU": 1} for _ in range(
                first_config.actor_num_nodes * first_config.actor_num_gpus_per_node)]
            pg = placement_group(bundles, strategy="PACK")
            ray.get(pg.ready())

        # 3. vLLM engines (1 per population)
        vllm_engines = None
        if first_config.vllm_num_engines is not None and first_config.vllm_num_engines > 0:
            max_len = first_config.max_len if first_config.max_len else \
                first_config.prompt_max_len + first_config.generate_max_len
            vllm_engines = create_vllm_engines(
                1,  # only 1 engine per population
                first_config.vllm_tensor_parallel_size,
                pretrain,
                self.get_seed(1),
                first_config.enable_prefix_caching,
                first_config.enforce_eager,
                max_len,
                pg,
                first_config.vllm_gpu_memory_utilization,
                first_config.vllm_enable_sleep
            )

        # 4. DeepSpeed actor model (1 per population)
        actor_model = PPORayActorGroup(
            first_config.actor_num_nodes,
            first_config.actor_num_gpus_per_node,
            ActorModelRayActor,
            pg=pg,
            num_gpus_per_actor=0.2 if pg else 1,
        )

        # 5. Reference model (1 per population)
        ref_model = PPORayActorGroup(
            first_config.ref_num_nodes,
            first_config.ref_num_gpus_per_node,
            ReferenceModelRayActor,
            pg=pg,
            num_gpus_per_actor=0.2 if pg else 1,
        )

        # 6. Initialize shared models
        eos_token_id = tokenizer.eos_token_id

        refs = ref_model.async_init_model_from_pretrained(
            self.strategy, pretrain)
        ray.get(refs)

        refs = actor_model.async_init_model_from_pretrained(
            self.strategy, pretrain,
            self._max_steps, rolename=f"actor_{pop_id}",
            eos_token_id=eos_token_id)
        ray.get(refs)

        # Initialize trainers with shared vLLM engines
        refs = actor_model.async_init_actor_trainer(
            None,           # no critic (CAPO doesn't use it)
            ref_model,      # reference model group
            None,           # no reward models
            None,           # no remote_rm_url
            vllm_engines=vllm_engines
        )
        ray.get(refs)

        base_model_state = ray.get([w.save_adapter.remote() for w in actor_model._actor_handlers])[0]

        # 8. Create lightweight Agent objects (one per agent, sharing engines)
        agents = []
        for agent_id, agent_config in agent_configs:
            for key, value in global_config.default_agent.items():
                if key not in agent_config:
                    agent_config[key] = value

            agent = Agent(
                agent_id=agent_id,
                agent_config=agent_config,
                vllm_engines=vllm_engines,       # shared
                actor_model_group=actor_model,    # shared
                critic_model_group=None,           # CAPO doesn't use critic
                tokenizer=tokenizer,              # shared
                generate_kwargs=generate_kwargs,
                is_reasoning_model=agent_config.is_reasoning_model,
                population_id=pop_id,
                adapter_state=base_model_state,
            )
            agents.append(agent)

        print(f"[Population {pop_id}] Created shared engines: "
              f"1 DeepSpeed + 1 ref + 1 vLLM for {len(agents)} agents")
        return agents

    def _init_populations_shared(self):
        """Initialize all agents using per-population shared engines."""
        for _, config in self.agent_configs:
            for key, value in self.args.default_agent.items():
                if key not in config:
                    config[key] = value
        all_agents = []
        for pop_id, configs in population_layout(self.agent_configs).items():
            pretrain = configs[0][1].pretrain
            agents = self._init_population(pop_id, pretrain, configs, self.args)
            all_agents.extend(agents)

        return all_agents

    def run(self):
        # update steps if load checkpoints
        num_update_steps_per_episodes, consumed_samples = self.load_checkpoint_steps()

        # start fitting
        self.fit(
            consumed_samples=consumed_samples,
            num_update_steps_per_episodes=num_update_steps_per_episodes
        )

        # save actor and critic workers in agent
        for agent in self.agent_list:
            agent.save_actor_and_critic_model(folder="step-final")
            if self.args.shared_agents:
                break

        if self.credit_model is not None:
            self.credit_model.async_save_model()


    def generate_shared_samples(self, steps, rand_prompts):
        # TODO: world_size of differnt agents should be same!!!
        world_size = None
        for agent in self.agent_list:
            if agent.actor_model_group is not None:
                world_size = agent.actor_model_group.world_size
                break

        any_key = next(iter(rand_prompts.keys()))
        length = len(rand_prompts[any_key])
        chunk_size = (length + world_size - 1) // world_size
        chunked = [dict() for _ in range(world_size)]
        for key, data_list in rand_prompts.items():
            for i in range(world_size):
                start_idx = i * chunk_size
                end_idx = min(start_idx + chunk_size, length)
                sub_slice = data_list[start_idx:end_idx]
                chunked[i][key] = sub_slice

        all_refs = []
        for rank in range(world_size):
            samples_ref = generate_samples_remote.remote(
                self.world, chunked[rank], rank, world_size)
            all_refs.append(samples_ref)

        # TODO: build chain-level samples, along with agent_id for each samples.sequences
        # training prime and compute implicit rewards
        # 1) firstly, compute log_probs_ref and save in samples
        # 2) then, training prime model with samples
        # 3) later,compute implicit rewards and save in samples
        # 4) finally, pass samples to actor models
        if self.args.credit_model is None or steps <= self.args.warmup_steps_for_credit:
            all_results = [r["sample"] for r in ray.get(all_refs)]
            credit_status = None
        else:
            all_results = sum([r["sample"] for r in ray.get(all_refs)], [])
            all_results_with_rewards_refs = self.credit_model.async_fit_and_reward_credit_model(
                    steps, all_results)

            all_results = ray.get(all_results_with_rewards_refs)
            all_results_with_rewards = [a[0] for a in all_results]
            # get credit status on rank 0
            credit_status = [a[1] for a in all_results if a[1]["is_rank_0"]][0]
            del credit_status["is_rank_0"]
            credit_status["credit/token_score"] = self.compute_average_rewards(
                all_results_with_rewards)

        sharded_data_refs = [[None for _ in range(world_size)] for _ in range(self.num_agents)]

        # Compute CAPO advantages (three-level hierarchical normalization)
        if self.args.advantage_estimator == "CAPO":
            shards = (all_results if self.credit_model is None or steps <= self.args.warmup_steps_for_credit
                      else all_results_with_rewards)
            self._compute_CAPO_advantages(shards)

        # Create samples for each agent from samples.info
        for rank in range(world_size):
            # TODO: build agent-level samples
            # process_rewards
            if self.credit_model is None or steps <= self.args.warmup_steps_for_credit:
                shared_data = all_results[rank]
            else:
                shared_data = all_results_with_rewards[rank]
                self.apply_agent_level_reward_shaping(shared_data)

            if self.args.shared_agents:
                rank_samples = []
                if isinstance(shared_data[0], Samples):
                    for agent_id in range(self.num_agents):
                        rank_samples.extend([samples.info[agent_id] for samples in shared_data])
                elif isinstance(shared_data[0], list):
                    for agent_id in range(self.num_agents):
                        rank_samples.extend(shared_data[agent_id])

                sharded_data_refs[0][rank] = ray.put(rank_samples)
            else:
                # get agent data from samples and put into sharded_data_refs for each agent
                for agent_id in range(self.num_agents):
                    if isinstance(shared_data[0], Samples) and self.args.agent_workflow in ["chain-of-agents", "mixture-of-agents"]:
                        rank_data = [samples.info[agent_id] for samples in shared_data]
                    elif isinstance(shared_data[0], list) and self.args.agent_workflow in ["multi-agents-debate", "parallel"]:
                        rank_data = shared_data[agent_id]
                    elif isinstance(shared_data[0], list) and self.args.agent_workflow == "comas":
                        rank_data = shared_data[agent_id]

                    sharded_data_refs[agent_id][rank] = ray.put(rank_data)

        if self.evolution is not None:
            shards = all_results if self.credit_model is None or steps <= self.args.warmup_steps_for_credit else all_results_with_rewards
            self._last_experiences = [row for rank, shard in enumerate(shards)
                                      for batches in shard for batch in batches
                                      for row in trajectories(batch, steps, rank)]

        return sharded_data_refs, None, credit_status

    def apply_agent_level_reward_shaping(self, shared_data):
        for samples in shared_data:
            # Ensure each sample has exactly num_agents
            assert len(samples.info) == self.num_agents, \
                f"Found {len(samples.info)} info entries, expected {self.num_agents}"

            packing_agent_rewards = [[] for _ in range(self.num_agents)]
            for agent_level_scores in samples.agent_level_scores:
                for agent_id, agent_score in enumerate(agent_level_scores):
                    packing_agent_rewards[agent_id].append(agent_score)

            # Now put agent-level rewards into samples.info
            for i, agent_rewards in enumerate(packing_agent_rewards):
                agent_rewards = torch.tensor(agent_rewards, device="cpu", dtype=torch.float)
                verifier_rewards = samples.info[i].labels
                assert len(agent_rewards) == len(verifier_rewards), f"{len(agent_rewards)} vs {len(verifier_rewards)}"
                credit_coef = getattr(self.args, "credit_score_coef", 1.0)
                verifier_coef = getattr(self.args, "verifier_score_coef", 1.0)
                samples.info[i].labels = agent_rewards * credit_coef + verifier_rewards * verifier_coef

    def set_agent_vllm_engine(self, command):
        if self.args.vllm_enable_sleep:
            from marti.models.vllm.engine import batch_vllm_engine_call
            for agent in self.agent_list:
                batch_vllm_engine_call(agent.vllm_engines, command)

    def _compute_CAPO_advantages(self, shards):
        from marti.capo import assign
        variant = getattr(self.args, "capo_variant", "original")
        if variant in ("reinforce", "reinforce_baseline") and (
                self.args.gamma != 1 or not self.args.use_kl_loss or not self.args.mask_truncated_completions):
            raise ValueError("return whitening requires undiscounted rewards, separate KL and completion masking")
        counts = assign(shards, self.args.n_samples_per_prompt, self.num_agents, variant)
        if variant in ("A", "B") and self.evolution is not None:
            if counts.shape != (32,6):
                raise ValueError("expected 32 complete rollout questions")
            self.evolution.coverage_window.append({a.agent_id: col for a,col in zip(self.agent_list,counts.T)})

    def compute_average_rewards(self, all_samples):
        all_rewards = []
        for samples in sum(all_samples, []):
            all_rewards.extend([rewards.sum().item()
                               for rewards in samples.agent_level_scores])
        return np.mean(all_rewards)
    
    def step(self, rand_prompts, episode, steps, pbar):
        if getattr(self.args, "shared_deepspeed_engines", False):
            return self._step_shared_engines(rand_prompts, episode, steps, pbar)

        self.set_agent_vllm_engine("wake_up")
        # make shared samples refs
        shared_data_refs, sft_dataset, credit_status = self.generate_shared_samples(steps, rand_prompts=rand_prompts)
        self.set_agent_vllm_engine("sleep")

        # if steps <= self.args.warmup_steps_for_credit:
        #     self.save_logs(self.args, steps, credit_status, None)
        #     steps += 1
        #     pbar.set_postfix(credit_status)
        #     pbar.update()
        #     return None

        # start training each agent
        refs = []
        
        agent_set = range(self.num_agents)

        # if self.args.use_iterative_agent_training:
        #     agent_set = [episode % self.num_agents]

        # We only train the first agent
        if self.args.shared_agents:
            agent_set = [0]

        for idx in agent_set:
            if self.agent_list[idx].agent_config.is_tuning:
                refs.extend(self.agent_list[idx].actor_model_group.async_fit_actor_model(steps, shared_data_refs[idx], sft_dataset))

        all_results = ray.get(refs)
        all_results = [result for result in all_results if result["is_rank_0"]]

        assert len(all_results) > 0, "No results from actor model."

        logs_dict, perf_stats = {}, {}
        for result in all_results:
            cur_logs_dict, cur_perf_stats, agent_id = result["status"], result["perf_stats"], result["agent"]
            logs_dict.update({f"{agent_id}/{k}": v for k, v in cur_logs_dict.items()})
            if cur_perf_stats is not None:
                perf_stats.update({f"{agent_id}/{k}": v for k, v in cur_perf_stats.items()})

        if credit_status is not None:
            logs_dict.update(credit_status)

        return [logs_dict, perf_stats]

    def _generate_population_sequential(self, pop_id, agents, rand_prompts, steps):
        """Generate samples for all agents in one population sequentially.

        Within a population, agents share the same vLLM engine, so generation
        must be serial (load_adapter → broadcast → generate → unload).
        """
        shared_actor = agents[0].actor_model_group
        results = {}

        for agent in agents:
            workers = shared_actor._actor_handlers
            ray.get([w.load_adapter.remote(agent.adapter_state) for w in workers])
            ray.get([w.broadcast_to_vllm.remote() for w in workers])

            # Generate samples for this agent only
            agent_data = self._generate_for_single_agent(
                agent, rand_prompts, steps)
            results[agent.agent_id] = agent_data

        return results

    def _train_population_sequential(self, pop_id, agents, shared_data_refs, sft_dataset, steps):
        """Train all agents in one population sequentially.

        Within a population, agents share the same DeepSpeed actor, so training
        must be serial (restore policy and optimizer → train → save both).
        """
        shared_actor = agents[0].actor_model_group
        logs_dict, perf_stats = {}, {}

        for agent in agents:
            if not agent.agent_config.is_tuning:
                continue

            workers = shared_actor._actor_handlers
            capture = (self.args.perturbation_noise_scaling == "approx_fisher" or
                       self.args.perturbation_layer_selection == "top_k_layers")
            capture = (capture and self.evolution is not None and
                       getattr(self.args, "evolution_mode", "full") not in ("shared_sft", "no_mutation"))
            decay = self.args.perturbation_fisher_decay if capture else None
            ray.get([w.begin_policy.remote(agent.agent_id, agent.adapter_state, decay) for w in workers])

            # Train — use async_fit_actor_model to dispatch to ALL ranks
            # (ZeRO-3 requires all ranks to participate in forward/backward)
            per_rank_refs = shared_data_refs[agent.agent_id]
            train_refs = shared_actor.async_fit_actor_model(steps, per_rank_refs, sft_dataset)
            results = ray.get(train_refs)
            results = [r for r in results if r["is_rank_0"]]

            if results:
                result = results[0]
                cur_logs = result["status"]
                cur_perf = result["perf_stats"]
                # Override agent name: use actual agent_id instead of shared rolename
                agent_id = agent.agent_id
                logs_dict.update({f"{agent_id}/{k}": v for k, v in cur_logs.items()})
                if cur_perf is not None:
                    perf_stats.update({f"{agent_id}/{k}": v for k, v in cur_perf.items()})

            agent.adapter_state = ray.get([w.finish_policy.remote(agent.agent_id) for w in workers])[0]

        return logs_dict, perf_stats

    def _step_shared_engines(self, rand_prompts, episode, steps, pbar):
        """Step function for shared DeepSpeed/vLLM engine mode.

        Each population has 1 shared DeepSpeed engine + 1 shared vLLM engine.
        Within a population, agents are sequential (shared engine can only hold
        one agent's merged weights at a time).
        Across populations, generation and training run in parallel since they
        use independent engines.
        """
        populations = self._group_agents_by_population()
        sft_dataset = None

        generation_start = perf_counter()
        # Phase 1: Generate samples — parallel across populations,
        # sequential within each population (shared vLLM engine).
        # Each population uses independent engines, so no contention.
        with ThreadPoolExecutor(max_workers=len(populations)) as pool:
            gen_futures = {
                pop_id: pool.submit(
                    self._generate_population_sequential,
                    pop_id, agents, rand_prompts, steps)
                for pop_id, agents in populations.items()
            }
            all_agent_results = {}
            for pop_id, fut in gen_futures.items():
                all_agent_results.update(fut.result())

        generation_end = perf_counter()
        # Phase 2: Compute CAPO advantages (needs all agents' samples)
        # Restructure: {agent_id: {"sample": [batch1, batch2, ...]}} →
        #              [[agent_0_batches], [agent_1_batches], ...]
        agent_ids = [a.agent_id for a in self.agent_list]
        shared_data = []
        for agent_id in agent_ids:
            result = all_agent_results[agent_id]
            if isinstance(result, dict) and "sample" in result:
                shared_data.append(result["sample"])
            else:
                shared_data.append(result)

        if self.args.advantage_estimator == "CAPO":
            self._compute_CAPO_advantages([shared_data])

        if self.evolution is not None:
            self._last_experiences = [row for batches in shared_data for batch in batches
                                      for row in trajectories(batch, steps)]

        # Restructure back to per-agent data
        per_agent_data = {}
        for i, agent_id in enumerate(agent_ids):
            width = next(a.actor_model_group.world_size for a in self.agent_list if a.agent_id == agent_id)
            per_agent_data[agent_id] = [ray.put(part) for part in shard_batches(shared_data[i], width)]

        update_start = perf_counter()
        # Phase 3: Train — parallel across populations,
        # sequential within each population (shared DeepSpeed actor)
        with ThreadPoolExecutor(max_workers=len(populations)) as pool:
            train_futures = {
                pop_id: pool.submit(self._train_population_sequential, pop_id, agents, per_agent_data, sft_dataset, steps)
                for pop_id, agents in populations.items()
            }
            logs_dict, perf_stats = {}, {}
            for pop_id, fut in train_futures.items():
                pop_logs, pop_perf = fut.result()
                logs_dict.update(pop_logs)
                perf_stats.update(pop_perf)

        update_end = perf_counter()
        self._phase_seconds = dict(generation_and_scoring=generation_end-generation_start,
                                   preparation=update_start-generation_end,
                                   update=update_end-update_start)
        for aid, batches in zip(agent_ids, shared_data):
            logs_dict[f"{aid}/reward"] = torch.cat([b.labels for b in batches]).float().mean().item()

        if hasattr(self.args, "schedule_rollouts"):
            from marti.capo import rollout_record
            from pathlib import Path
            import json
            evidence = rollout_record(rand_prompts["prompt"], shared_data, agent_ids,
                                      self.args.seed, steps, self.args.n_samples_per_prompt)
            evidence.update(variant=self.args.capo_variant, evolution=self.args.evolution_mode)
            directory = Path(self.args.save_path)/"rollouts"
            directory.mkdir(parents=True,exist_ok=True)
            with (directory/f"{steps:04}.json").open("x") as target:
                json.dump(evidence,target)

        # Release ObjectRefs so Ray GC can reclaim object store memory
        del per_agent_data
        del all_agent_results
        del shared_data

        return [logs_dict, perf_stats]

    def evaluate_samples(self, steps, eval_dataset, task="default"):
        if not self.args.shared_deepspeed_engines or self.args.agent_workflow != "parallel":
            return super().evaluate_samples(steps, eval_dataset, task)
        from pathlib import Path
        import json
        from marti.scoring import six_scores
        inputs = eval_dataset.get_all_prompts()
        if getattr(self.args, "rollout_limit", 200) in (2, 9):
            inputs = inputs[:8]
        prompts = self.list_of_dicts_to_dict_of_lists(inputs)
        output = Path(self.args.save_path) / "evaluation" / f"step-{steps}"
        output.mkdir(exist_ok=True, parents=True)
        columns = []
        from marti.capo import stream_seed
        from marti.scaling import validation_draws
        slots=range(len(self.agent_list))
        if hasattr(self.args,"population_count"):
            slots=validation_draws(self.args.population_count,self.args.agents_per_population)
        previous=None
        for draw,index in enumerate(slots):
            agent=self.agent_list[index]
            if index != previous:
                workers = agent.actor_model_group._actor_handlers
                ray.get([w.load_adapter.remote(agent.adapter_state) for w in workers])
                ray.get([w.broadcast_to_vllm.remote() for w in workers])
                previous=index
            metadata=agent.get_metadata()
            metadata["rollout_seed"]=stream_seed(self.args.seed,steps,"dev/"+task,draw)
            world = MultiAgentWorld(strategy=self.strategy, agents=[metadata])
            rows = world.evaluate_samples(prompts)["metadata"]
            if [r["indice"] for r in rows] != [str(item["indice"]) for item in inputs]:
                raise ValueError("evaluation order mismatch")
            columns.append([r["score"] for r in rows])
            for j,row in enumerate(rows):
                row.update(draw=draw,policy=agent.agent_id,seed=metadata["rollout_seed"]+j)
            (output / f"{task}-{agent.agent_id}-draw{draw}.json").write_text(json.dumps(rows))
        by_question = list(zip(*columns))
        if len(columns) == 6:
            metrics = six_scores(by_question)
        else:
            metrics = {"mean1": sum(map(sum, by_question))/(len(columns)*len(inputs))}
        (output / f"{task}-metrics.json").write_text(json.dumps(metrics))
        return metrics["mean1"]

    def _rotate_checkpoints(self, save_path, max_num):
        """Keep only the latest max_num checkpoint folders, delete older ones."""
        import os
        import shutil
        
        ckpt_base = os.path.join(save_path, "checkpoint")
        if not os.path.exists(ckpt_base):
            return
        
        # Get all step-* directories with modification time
        step_dirs = []
        for d in os.listdir(ckpt_base):
            if d.startswith("step-"):
                full_path = os.path.join(ckpt_base, d)
                if os.path.isdir(full_path):
                    step_dirs.append((full_path, os.path.getmtime(full_path)))
        
        if len(step_dirs) <= max_num:
            return
        
        # Sort by modification time (oldest first)
        step_dirs.sort(key=lambda x: x[1])
        
        # Delete oldest checkpoints
        to_delete = len(step_dirs) - max_num
        for i in range(to_delete):
            path = step_dirs[i][0]
            try:
                shutil.rmtree(path)
                self.strategy.print(f"Deleted old checkpoint: {path}")
            except Exception as e:
                self.strategy.print(f"Failed to delete {path}: {e}")
    
    def _group_agents_by_population(self):
        """Group self.agent_list by population_id.

        Returns: {pop_id: [Agent, Agent, ...]}
        """
        populations = {}
        for agent in self.agent_list:
            pop_id = agent.population_id or "default"
            if pop_id not in populations:
                populations[pop_id] = []
            populations[pop_id].append(agent)
        return populations

    def _cache_per_agent_worlds(self):
        """Pre-create per-agent worlds and cache them via ray.put().

        Tokenizers contain unpicklable function refs (e.g., to_custom_binary).
        By calling ray.put() once during build(), Ray serializes and stores the
        object in its object store. Subsequent calls reuse the cached reference
        without re-pickling.

        Must be called after agent list is built/updated (including after evolution).
        """
        self._per_agent_world_refs = {}
        for agent in self.agent_list:
            single_metadata = [agent.get_metadata()]
            temp_world = MultiAgentWorld(
                strategy=self.strategy,
                agents=single_metadata,
                shared_tokenizer=self.shared_tokenizer,
            )
            self._per_agent_world_refs[agent.agent_id] = ray.put(temp_world)

    def _generate_for_single_agent(self, agent, rand_prompts, steps):
        """Generate samples using only one agent's model (via shared vLLM engine).

        The shared vLLM engine should already have this agent's merged weights
        broadcast before this method is called.

        Returns: processed sample data for this agent
        """
        # Use pre-cached world reference (pickled once during build/evolution)
        world_ref = self._per_agent_world_refs.get(agent.agent_id)
        if world_ref is None:
            # Fallback: cache now if not found (e.g., new agent after evolution)
            single_metadata = [agent.get_metadata()]
            temp_world = MultiAgentWorld(
                strategy=self.strategy,
                agents=single_metadata,
                shared_tokenizer=self.shared_tokenizer,
            )
            world_ref = ray.put(temp_world)
            self._per_agent_world_refs[agent.agent_id] = world_ref

        # Generate using the standard flow but with single agent
        world_size = 1  # single rank for single agent generation
        from marti.capo import stream_seed
        all_prompts = dict(rand_prompts, rollout_seed=stream_seed(
            self.args.seed, steps, "rollout", agent.agent_id))

        samples_ref = generate_samples_remote.remote(
            world_ref, all_prompts, 0, world_size)
        result = ray.get(samples_ref)

        # Multi-agent parallel workflow returns:
        #   {"sample": [[batch1, batch2, ...]]}   (one list per agent)
        # Since we only have 1 agent (single_metadata), extract agent 0's batch list.
        if isinstance(result, dict) and "sample" in result:
            samples_data = result["sample"]
            if isinstance(samples_data, list) and len(samples_data) > 0:
                if isinstance(samples_data[0], list):
                    # Extract agent 0's batch list: [[batch1, batch2, ...]] → [batch1, batch2, ...]
                    result["sample"] = samples_data[0]
        return result

    def _build_sharded_data_refs(self, all_agent_data):
        """Convert per-agent generation results into sharded data refs
        compatible with async_fit_actor_model.
        """
        shared_data_refs = {}
        for agent_id, data in all_agent_data.items():
            if isinstance(data, dict) and "sample" in data:
                # Put sample data into Ray object store
                shared_data_refs[agent_id] = ray.put(data["sample"])
            else:
                shared_data_refs[agent_id] = ray.put(data)
        return shared_data_refs

    def _build_populations_config(self):
        return {name: {"base_model": members[0][1].pretrain,
                       "agents_per_population": len(members)}
                for name, members in population_layout(self.agent_configs).items()}

    def fit(self, consumed_samples=0, num_update_steps_per_episodes=1):
        """
        Override BaseController.fit() to add evolution hooks.

        After each RL step:
        1. Record rewards for fitness computation
        2. Check if evolution should trigger (every e steps)
        3. If so, run evolution cycle
        """
        args = self.args

        num_rollouts_per_episodes = (
            num_update_steps_per_episodes
            * args.train_batch_size
            // args.max_epochs
            // args.rollout_batch_size
            // args.n_samples_per_prompt
        )

        # Restore step and start_epoch
        steps = consumed_samples // args.rollout_batch_size + 1
        start_episode = consumed_samples // args.rollout_batch_size // num_rollouts_per_episodes
        consumed_samples = consumed_samples % (
            num_rollouts_per_episodes * args.rollout_batch_size)

        # Eval before training
        self.save_logs(args, 0, self.evaluate_tasks(0), None)

        evolution_interval = getattr(args, "evolution_interval", 20)

        for episode in range(start_episode, args.num_episodes):
            if isinstance(self.prompts_dataloader.sampler, ResumableRandomSampler):
                self.prompts_dataloader.sampler.set_epoch(
                    episode, consumed_samples=0
                )
            pbar = tqdm(
                range(self.prompts_dataloader.__len__()),
                desc=f"Episode [{episode + 1}/{args.num_episodes}]"
            )

            for rand_prompts in self.prompts_dataloader:
                if steps > getattr(args, "rollout_limit", float("inf")):
                    break
                step_start = perf_counter()
                self._phase_seconds = {}
                step_result = self.step(rand_prompts, episode, steps, pbar)
                if step_result is None:
                    continue

                logs_dict, perf_stats = step_result

                # === EVOLUTION: Record rewards for fitness ===
                if self.evolution is not None:
                    self.evolution.record_step_reward(step_result, steps)

                # === EVOLUTION: Record experiences for SFT trajectory collection ===
                if self.evolution is not None:
                    experiences = getattr(self, "_last_experiences", [])
                    if experiences:
                        self.evolution.record_experiences(experiences)

                # === EVOLUTION: Check if evolution should trigger ===
                if self.evolution is not None and steps % evolution_interval == 0 and steps > 0:
                    evolution_start = perf_counter()
                    self.run_evolution_cycle(steps)
                    self._phase_seconds["evolution"] = perf_counter() - evolution_start

                if steps % args.eval_steps == 0:
                    eval_start = perf_counter()
                    logs_dict.update(self.evaluate_tasks(steps))
                    self._phase_seconds["validation"] = perf_counter() - eval_start

                if steps % args.save_steps == 0:
                    folder = f"step-{steps}"
                    for agent in self.agent_list:
                        agent.save_actor_and_critic_model(folder)
                        if self.args.shared_agents:
                            break
                    
                    # Rotate checkpoints: keep only the latest max_ckpt_num
                    if args.max_ckpt_num > 0:
                        # Use the first agent's ckpt_path as reference
                        ckpt_path = getattr(self.agent_list[0].agent_config, 'ckpt_path', 
                                          self.agent_list[0].agent_config.save_path)
                        self._rotate_checkpoints(ckpt_path, args.max_ckpt_num)

                self.save_logs(args, steps, logs_dict, perf_stats)

                if hasattr(args, "schedule_rollouts"):
                    import json
                    from pathlib import Path
                    timings = Path(args.save_path) / "timings"
                    timings.mkdir(parents=True, exist_ok=True)
                    with (timings / f"{steps:04}.json").open("x") as stream:
                        json.dump(dict(step=steps, seconds=perf_counter()-step_start,
                                       phases=self._phase_seconds), stream, allow_nan=False)

                pbar.set_postfix(logs_dict)
                pbar.update()
                steps = steps + 1
            if steps > getattr(args, "rollout_limit", float("inf")):
                break

        if getattr(args, "rollout_limit", None) in (2, 9):
            if steps != args.rollout_limit + 1:
                raise RuntimeError("incomplete debug run")
            if args.rollout_limit == 9 and args.evolution_enabled and (self.evolution is None or self.evolution.evolution_step != 1):
                raise RuntimeError("expected one evolution cycle")
            self.save_logs(args, steps - 1, self.evaluate_tasks(steps - 1), None)

        if self._wandb is not None:
            self._wandb.finish()
        if self._tensorboard is not None:
            self._tensorboard.close()

    def run_evolution_cycle(self, steps):
        """
        Execute one full evolution cycle.

        Called every `evolution_interval` steps when evolution_enabled=True.
        """
        print(f"\n[Evolution] Triggering evolution cycle at step {steps}")

        # Run the full evolution cycle
        self.agent_list = self.evolution.run_evolution_cycle(
            agent_list=self.agent_list,
            agent_configs=self.agent_configs,
            step=steps,
        )

        # Rebuild the world with updated agents
        self.world = MultiAgentWorld(
            strategy=self.strategy,
            agents=[agent.get_metadata() for agent in self.agent_list],
            shared_tokenizer=self.shared_tokenizer,
        )

        # Re-cache per-agent worlds after evolution changed agents
        self._cache_per_agent_worlds()

        print(f"[Evolution] Cycle complete. Population rebuilt.\n")
