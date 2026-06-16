"""
Natural Selection for Evolutionary Ecosystem.

Selects top-k agents per population based on fitness scores.
Fitness is computed as the mean reward over the last f (fitness_lookback_steps) RL steps.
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
        Select top-k agents per population.

        Args:
            agent_list: full list of Agent objects
            agent_list_by_pop: {pop_name: [(agent_id, agent), ...]}
            fitness_scores: {agent_id: score}

        Returns:
            {pop_name: [(agent_id, agent, score), ...]} sorted descending by score
        """
        selected = {}

        for pop_name, agents in agent_list_by_pop.items():
            # Score each agent in this population
            scored = []
            for agent_id, agent in agents:
                score = fitness_scores.get(agent_id, 0.0)
                scored.append((agent_id, agent, score))

            # Sort by fitness descending
            scored.sort(key=lambda x: x[2], reverse=True)

            # Select top-k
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
