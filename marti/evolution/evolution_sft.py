"""
Evolution SFT: Fine-tuning based on RL best trajectories.

Instead of using user-provided SFT data, this module uses the best
trajectories collected from recent RL training (last f steps) to
perform SFT on the selected (top-k) agents.

This allows the population to learn from its own best experiences.
"""
import torch
import ray
from typing import List, Dict, Tuple, Optional


class EvolutionSFT:
    """
    SFT training on best RL trajectories for evolution.

    During evolution:
    1. Collect best trajectories from recent RL experiences (last f steps)
    2. Build SFT dataset from (prompt, best_response) pairs
    3. Fine-tune each selected agent on this dataset
    """

    def __init__(self, args):
        self.args = args
        self.sft_epochs = getattr(args, "evolution_sft_epochs", 1)
        self.sft_lr = getattr(args, "evolution_sft_lr", 1e-5)
        # SFT 作用程度调节参数
        self.sft_loss_scale = getattr(args, "evolution_sft_loss_scale", 1.0)  # 缩放 SFT loss
        self.sft_weight = getattr(args, "evolution_sft_weight", 1.0)  # SFT 权重（相对于 RL）
        self.sft_num_trajectories = getattr(args, "evolution_sft_num_trajectories", 10)  # 使用的轨迹数量
        self.sft_batch_size = getattr(args, "evolution_sft_batch_size", 4)  # SFT batch size

    def train_on_best_trajectories(
        self,
        pop_name: str,
        selected_agents: List[Tuple],
        best_trajectories: List[dict],
    ):
        """
        Fine-tune selected agents on best RL trajectories.

        Args:
            pop_name: population name
            selected_agents: [(agent_id, agent, score), ...]
            best_trajectories: from TrajectoryCollector,
                              list of {"sequences", "attention_mask", "action_mask", "reward"}
        """
        if not best_trajectories or not selected_agents:
            print(f"[EvolutionSFT] Skipping SFT for {pop_name}: no trajectories or agents")
            return

        # Limit number of trajectories to use
        trajectories_to_use = best_trajectories[:self.sft_num_trajectories]

        print(
            f"[EvolutionSFT] Training {pop_name} on {len(trajectories_to_use)} "
            f"best trajectories (out of {len(best_trajectories)}) for {self.sft_epochs} epochs"
        )

        for agent_id, agent, score in selected_agents:
            if agent.actor_model_group is None:
                continue

            workers = agent.actor_model_group._actor_handlers
            if agent.adapter_state is not None:
                ray.get([w.load_adapter.remote(agent.adapter_state) for w in workers])
            # Send SFT request to each worker
            refs = []
            for worker in agent.actor_model_group._actor_handlers:
                ref = worker.sft_on_trajectories.remote(
                    trajectories_to_use,
                    self.sft_epochs,
                    self.sft_lr,
                    self.sft_batch_size,
                    self.sft_loss_scale,
                    self.sft_weight,
                )
                refs.append(ref)

            ray.get(refs)
            if agent.adapter_state is not None:
                agent.adapter_state = ray.get([w.save_adapter.remote() for w in workers])[0]
