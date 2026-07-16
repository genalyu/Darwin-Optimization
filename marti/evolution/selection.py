"""
Natural Selection for Evolutionary Ecosystem.

Selects top-k agents per population based on fitness scores.
Fitness is computed as the mean reward over the last f (fitness_lookback_steps) RL steps.

Selection strategies:
  1. Per-population top-k (default): each population independently selects top-k
  2. Global top-k + min per population: select globally best agents, ensure diversity
"""
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple


class NaturalSelector:
    """
    Per-population natural selection.

    For each population independently:
    1. Compute fitness = mean reward over last f steps
    2. Rank agents by fitness
    3. Select top-k survivors
    """

    def __init__(self, args):
        self.args = args
        self.top_k = getattr(args, "selection_top_k", 2)
        self.lookback_f = getattr(args, "fitness_lookback_steps", 3)
        # 自然选择策略参数
        self.global_top_k = getattr(args, "selection_global_top_k", None)  # 全局 top-k，None 表示禁用
        self.min_per_pop = getattr(args, "selection_min_per_pop", 2)  # 每个 population 最少选几个

    def compute_fitness(self, reward_history: Dict[str, List[float]]) -> Dict[str, float]:
        """
        Compute fitness for each agent as mean reward over last f steps.

        Args:
            reward_history: {agent_id: [reward_step_1, reward_step_2, ...]}
                           Each entry is the mean reward for that agent at that step.

        Returns:
            {agent_id: fitness_score}
        """
        fitness = {}
        for agent_id, rewards in reward_history.items():
            if not rewards:
                fitness[agent_id] = 0.0
                continue
            # Take last f steps
            recent = rewards[-self.lookback_f:]
            fitness[agent_id] = float(np.mean(recent))
        return fitness

    def select_per_population(
        self,
        agent_list: list,
        agent_list_by_pop: Dict[str, list],
        fitness_scores: Dict[str, float],
    ) -> Dict[str, List[Tuple]]:
        """
        Select top-k agents per population with global top-k strategy.

        Strategy (when global_top_k is enabled):
        1. For each population, reserve min_per_pop strongest agents
        2. Remaining slots = global_top_k - sum(reserved)
        3. Fill remaining slots globally from unselected agents by fitness
        4. If global_top_k is None: per-population top-k (original behavior)

        Args:
            agent_list: full list of Agent objects
            agent_list_by_pop: {pop_name: [(agent_id, agent), ...]}
            fitness_scores: {agent_id: score}

        Returns:
            {pop_name: [(agent_id, agent, score), ...]} sorted descending by score
        """
        selected = {}

        # Global top-k strategy
        if self.global_top_k is not None:
            selected_by_pop = defaultdict(list)
            selected_ids = set()

            # Step 1: 每个 population 保底选 min_per_pop 个最强 agent
            for pop_name, agents in agent_list_by_pop.items():
                pop_scored = []
                for agent_id, agent in agents:
                    score = fitness_scores.get(agent_id, 0.0)
                    pop_scored.append((agent_id, agent, score))

                # 按 fitness 降序排序，选前 min_per_pop 个
                pop_scored.sort(key=lambda x: x[2], reverse=True)
                n_reserve = min(self.min_per_pop, len(pop_scored))

                for agent_id, agent, score in pop_scored[:n_reserve]:
                    selected_by_pop[pop_name].append((agent_id, agent, score))
                    selected_ids.add(agent_id)

            # Step 2: 计算剩余名额
            total_reserved = sum(len(v) for v in selected_by_pop.values())
            remaining_slots = max(0, self.global_top_k - total_reserved)

            # Step 3: 从所有未选中的 agents 中按 fitness 全局竞争剩余名额
            if remaining_slots > 0:
                all_unselected = []
                for pop_name, agents in agent_list_by_pop.items():
                    for agent_id, agent in agents:
                        if agent_id not in selected_ids:
                            score = fitness_scores.get(agent_id, 0.0)
                            all_unselected.append((agent_id, agent, score, pop_name))

                # 按 fitness 降序排序
                all_unselected.sort(key=lambda x: x[2], reverse=True)

                # 选前 remaining_slots 个
                for agent_id, agent, score, pop_name in all_unselected[:remaining_slots]:
                    selected_by_pop[pop_name].append((agent_id, agent, score))
                    selected_ids.add(agent_id)

            selected = dict(selected_by_pop)

        # 原有策略：每个 population 独立选择 top-k
        else:
            for pop_name, agents in agent_list_by_pop.items():
                scored = []
                for agent_id, agent in agents:
                    score = fitness_scores.get(agent_id, 0.0)
                    scored.append((agent_id, agent, score))

                scored.sort(key=lambda x: x[2], reverse=True)
                top_k = min(self.top_k, len(scored))
                selected[pop_name] = scored[:top_k]

        return selected

    def compute_fitness_from_step_results(
        self,
        step_results: List[dict],
    ) -> Dict[str, List[float]]:
        """
        Extract per-agent reward history from step results.

        Args:
            step_results: list of step result dicts from controller.step()
                         Each contains: {agent_id/metric: value}

        Returns:
            {agent_id: [mean_reward_per_step]}
        """
        reward_history = defaultdict(list)

        for result in step_results:
            if result is None:
                continue
            logs = result[0] if isinstance(result, (list, tuple)) else result
            if not isinstance(logs, dict):
                continue

            # Extract per-agent reward means
            for key, value in logs.items():
                if "/reward" in key or "/return" in key or "/rm" in key:
                    # Parse agent_id from key like "agent-0/reward"
                    parts = key.split("/")
                    if len(parts) >= 2:
                        agent_id = parts[0]
                        reward_history[agent_id].append(float(value))

        return dict(reward_history)
