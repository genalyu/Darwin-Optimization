"""
Trajectory Collector for evolution SFT.

Extracts the best (highest reward) trajectories from recent RL experiences.
These trajectories are used for SFT during the evolution cycle,
instead of user-provided SFT data.
"""
import torch
from typing import List, Tuple, Optional


class TrajectoryCollector:
    """
    Collect best trajectories from RL experiences for evolution SFT.

    For each task, finds the response with the highest reward.
    Returns (prompt_tokens, response_tokens, reward) tuples.
    """

    def __init__(self, args):
        self.args = args
        self.top_ratio = getattr(args, "trajectory_top_ratio", 0.5)
        # SFT 轨迹选择参数
        self.correct_threshold = getattr(args, "trajectory_correct_threshold", 0.5)  # reward >= 此值视为正确答案
        self.require_correct = getattr(args, "trajectory_require_correct", True)  # 是否只选择正确的轨迹

    def collect_best_trajectories(
        self,
        recent_experiences: list,
        top_ratio: float = None,
    ) -> List[dict]:
        """
        Extract best trajectories from recent RL experiences.

        Args:
            recent_experiences: list of Experience objects from the last f steps
            top_ratio: fraction of trajectories to keep (default 0.5)

        Returns:
            List of dicts: {
                "sequences": tensor of token ids,
                "attention_mask": tensor,
                "action_mask": tensor,
                "reward": float,
            }
        """
        if top_ratio is None:
            top_ratio = self.top_ratio

        all_trajectories = []

        for exp in recent_experiences:
            if exp is None:
                continue

            # Extract per-sample rewards
            if "reward" in exp.info:
                rewards = exp.info["reward"]
                if isinstance(rewards, torch.Tensor):
                    rewards = rewards.cpu()
                else:
                    rewards = torch.tensor(rewards)
            elif "return" in exp.info:
                rewards = exp.info["return"]
                if isinstance(rewards, torch.Tensor):
                    rewards = rewards.cpu()
                else:
                    rewards = torch.tensor(rewards)
            else:
                continue

            sequences = exp.sequences
            attention_mask = exp.attention_mask
            action_mask = exp.action_mask

            # Handle packed samples
            if isinstance(sequences, list):
                for i, (seq, rew) in enumerate(zip(sequences, rewards)):
                    all_trajectories.append({
                        "sequences": seq.cpu() if isinstance(seq, torch.Tensor) else seq,
                        "attention_mask": None,
                        "action_mask": None,
                        "reward": float(rew),
                    })
            else:
                batch_size = sequences.shape[0]
                for i in range(min(batch_size, len(rewards))):
                    traj = {
                        "sequences": sequences[i].cpu() if isinstance(sequences, torch.Tensor) else sequences[i],
                        "reward": float(rewards[i]),
                    }
                    if attention_mask is not None:
                        traj["attention_mask"] = attention_mask[i].cpu() if isinstance(attention_mask, torch.Tensor) else attention_mask[i]
                    if action_mask is not None:
                        traj["action_mask"] = action_mask[i].cpu() if isinstance(action_mask, torch.Tensor) else action_mask[i]
                    all_trajectories.append(traj)

        if not all_trajectories:
            return []

        # SFT 轨迹选择策略
        if self.require_correct:
            # 1. 只保留正确的轨迹（reward >= threshold）
            correct_trajectories = [
                t for t in all_trajectories if t["reward"] >= self.correct_threshold
            ]

            if not correct_trajectories:
                print(f"[TrajectoryCollector] Warning: No correct trajectories found (threshold={self.correct_threshold})")
                return []

            # 2. 按 reward 降序排序
            correct_trajectories.sort(key=lambda x: x["reward"], reverse=True)

            # 3. 取 top_ratio 比例，有多少用多少
            n_keep = max(1, int(len(correct_trajectories) * top_ratio))
            result = correct_trajectories[:n_keep]

            print(f"[TrajectoryCollector] Selected {len(result)} correct trajectories "
                  f"(out of {len(all_trajectories)} total, {len(correct_trajectories)} correct)")
            return result
        else:
            # 原有逻辑：仅按 reward 排序
            all_trajectories.sort(key=lambda x: x["reward"], reverse=True)
            n_keep = max(1, int(len(all_trajectories) * top_ratio))
            return all_trajectories[:n_keep]
