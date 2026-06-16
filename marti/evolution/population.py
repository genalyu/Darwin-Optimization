"""
Population Management for Evolutionary Ecosystem.

Handles:
  - Loading merged/perturbed weights into agent actor models
  - Rebuilding populations after evolution
  - Broadcasting new weights to vLLM engines

Population structure:
  a populations x b agents per population
  After evolution: x offspring per population replace the b agents
"""
import torch
import ray
from copy import deepcopy
from typing import Dict, List, Optional


class PopulationManager:
    """
    Manages multi-species population structure and replacement.

    Each population is a group of agents sharing the same base model architecture.
    After each evolution cycle, offspring models replace the current agents.
    """

    def __init__(self, args, populations_config: Dict[str, dict]):
        """
        Args:
            args: global config args
            populations_config: {pop_name: {"base_model": path, "agents_per_population": b}}
        """
        self.args = args
        self.populations_config = populations_config

    def build_agent_list_by_pop(
        self,
        agent_list: list,
        agent_configs: list,
    ) -> Dict[str, List[tuple]]:
        """
        Group agents by population based on their pretrain model path.

        Args:
            agent_list: list of Agent objects
            agent_configs: list of [agent_id, agent_config] pairs

        Returns:
            {pop_name: [(agent_id, agent), ...]}
        """
        agent_list_by_pop = {}

        # Build mapping from pretrain path to population name
        pretrain_to_pop = {}
        for pop_name, config in self.populations_config.items():
            pretrain_to_pop[config["base_model"]] = pop_name

        for i, (agent_id, agent_config) in enumerate(agent_configs):
            pretrain = getattr(agent_config, "pretrain", None)
            pop_name = pretrain_to_pop.get(pretrain, f"default_pop_{pretrain}")

            if pop_name not in agent_list_by_pop:
                agent_list_by_pop[pop_name] = []
            if i < len(agent_list):
                agent_list_by_pop[pop_name].append((agent_id, agent_list[i]))

        return agent_list_by_pop

    def rebuild_population(
        self,
        pop_name: str,
        offspring_models: List[Dict[str, torch.Tensor]],
        current_agents: List[tuple],
        b: int,
    ) -> List[tuple]:
        """
        Replace population agents with offspring models.

        Strategy:
        - If len(offspring) < b: fill remaining slots with copies of offspring[0] (noise=0)
        - If len(offspring) > b: take first b offspring
        - If len(offspring) == b: one-to-one replacement

        Args:
            pop_name: population name
            offspring_models: list of offspring state dicts
            current_agents: [(agent_id, agent), ...]
            b: target population size (agents_per_population)

        Returns:
            Updated [(agent_id, agent), ...]
        """
        if not offspring_models:
            return current_agents

        # Pad or trim offspring to match population size
        while len(offspring_models) < b:
            # Fill with copies of the stable (noise=0) offspring
            offspring_models.append(deepcopy(offspring_models[0]))
        offspring_models = offspring_models[:b]

        # Load new weights into agents
        new_agents = []
        for i, (agent_id, agent) in enumerate(current_agents[:b]):
            if i < len(offspring_models):
                self._load_weights_into_agent(agent, offspring_models[i])
            new_agents.append((agent_id, agent))

        return new_agents

    def _load_weights_into_agent(
        self,
        agent,
        model_weights: Dict[str, torch.Tensor],
    ):
        """
        Load a state dict into an agent's actor model.

        Handles DeepSpeed ZeRO by gathering parameters,
        copying new values, then broadcasting to vLLM engines.

        Args:
            agent: Agent object with actor_model_group
            model_weights: state dict to load
        """
        if agent.actor_model_group is None:
            return

        workers = agent.actor_model_group._actor_handlers
        if not workers:
            return

        # Send weights to the first worker (rank 0)
        # The worker will handle ZeRO gathering and vLLM broadcasting
        refs = []
        for worker in workers:
            ref = worker.load_state_dict.remote(model_weights)
            refs.append(ref)

        ray.get(refs)

        # Broadcast updated weights to vLLM engines
        if agent.vllm_engines is not None:
            try:
                for worker in workers:
                    worker._broadcast_to_vllm()
            except Exception as e:
                print(f"[PopulationManager] Warning: vLLM broadcast failed: {e}")
