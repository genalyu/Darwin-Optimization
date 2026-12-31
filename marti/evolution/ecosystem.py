"""
Evolutionary Ecosystem — Core Orchestrator.

Coordinates the complete evolution cycle:
  1. Compute fitness (last f steps)
  2. Natural selection: top-k per population
  3. Collect best RL trajectories
  4. Model merge (per population)
  5. Gaussian perturbation + reproduction
  6. Population replacement
  7. SFT on best trajectories (fine-tune offspring)
  8. Return updated agent_list
"""
import os
import json
import numpy as np
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from marti.evolution.selection import NaturalSelector
from marti.evolution.model_merge import ModelMerger
from marti.evolution.perturbation import GaussianPerturber
from marti.evolution.population import PopulationManager
from marti.evolution.trajectory_collector import TrajectoryCollector
from marti.evolution.problem_generator import ProblemGenerator
from marti.evolution.evolution_sft import EvolutionSFT


class EvolutionaryEcosystem:
    """
    Orchestrates the evolutionary ecosystem for multi-species CAPO.

    Three-level ecological metaphor:
      Level 3 (Response) → Individual self (生物个体的自我)
      Level 2 (Agent)    → Intra/inter-species competition (种内和种间竞争)
      Level 1 (Task)     → Different environments (不同环境)
    """

    def __init__(
        self,
        strategy,
        args,
        populations_config: Dict[str, dict],
        tokenizer=None,
    ):
        """
        Args:
            strategy: DeepSpeed strategy
            args: global config args
            populations_config: {pop_name: {"base_model": path, "agents_per_population": b}}
            tokenizer: shared tokenizer
        """
        self.mode = getattr(args, "evolution_mode", "full")
        if self.mode not in {"full", "no_mutation", "no_sft", "random", "shared_sft"}:
            raise ValueError("invalid evolution mode")
        if getattr(args, "capo_variant", "original") in ("A","B") and self.mode != "full":
            raise ValueError("A/B require the same full evolution protocol")
        self.strategy = strategy
        self.args = args
        from collections import deque
        self.coverage_window = deque(maxlen=3)
        self.populations_config = populations_config
        self.tokenizer = tokenizer

        # Initialize sub-components
        self.selector = NaturalSelector(args)
        self.merger = ModelMerger(args)
        self.perturber = GaussianPerturber(args)
        self.population_mgr = PopulationManager(args, populations_config)
        self.trajectory_collector = TrajectoryCollector(args)
        self.problem_gen = ProblemGenerator(args, tokenizer)
        self.sft_trainer = EvolutionSFT(args)

        # State
        self.reward_history = defaultdict(list)  # {agent_id: [reward_per_step]}
        self.experience_history = []  # Recent experiences for trajectory collection
        self.evolution_step = 0

        # Save directory
        self.save_dir = getattr(args, "evolution_save_dir", "./ckpt/evolution")
        os.makedirs(self.save_dir, exist_ok=True)

    def record_step_reward(self, step_result, step: int):
        """
        Record per-agent rewards from a training step.

        Called after each RL step to maintain reward history for fitness computation.

        Args:
            step_result: result from controller.step() — [logs_dict, perf_stats]
            step: current global step
        """
        if step_result is None:
            return

        logs = step_result[0] if isinstance(step_result, (list, tuple)) else step_result
        if not isinstance(logs, dict):
            return

        for key, value in logs.items():
            # Look for reward/return metrics per agent
            if key.endswith("/reward"):
                parts = key.split("/")
                if len(parts) >= 2:
                    agent_id = parts[0]
                    try:
                        self.reward_history[agent_id].append(float(value))
                    except (ValueError, TypeError):
                        pass

    def record_experiences(self, experiences: list):
        """
        Store recent experiences for trajectory collection.

        Called after experience making in the training loop.
        Keeps only the last f steps worth of experiences.
        """
        lookback = getattr(self.args, "fitness_lookback_steps", 3)
        self.experience_history.append(experiences)
        self.experience_history = self.experience_history[-lookback:]

    def run_evolution_cycle(
        self,
        agent_list: list,
        agent_configs: list,
        step: int,
    ) -> list:
        """
        Execute one complete evolution cycle.

        Args:
            agent_list: current list of Agent objects
            agent_configs: list of [agent_id, agent_config] pairs
            step: current global step

        Returns:
            Updated agent_list
        """
        self.evolution_step += 1
        print(f"\n{'='*60}")
        print(f"[Evolution] Starting evolution cycle #{self.evolution_step} at step {step}")
        print(f"{'='*60}")

        # Step 0: Agent-generated problems (if enabled)
        if getattr(self.args, "problem_generation_enabled", False):
            try:
                print("[Evolution] Step 0: Generating problems via agents...")
                k = getattr(self.args, "n_samples_per_prompt", 4)

                problems = self.problem_gen.generate_problems(agent_list)
                print(f"[Evolution] Generated {len(problems)} problems")

                if problems:
                    solutions = self.problem_gen.all_agents_solve_all_problems(
                        agent_list, problems, k=k
                    )
                    scores = self.problem_gen.score_solutions(problems, solutions)

                    # Augment reward_history with generated-problem scores
                    for agent_id, problem_scores in scores.items():
                        all_scores = []
                        for pidx, score_list in problem_scores.items():
                            all_scores.extend(score_list)
                        if all_scores:
                            mean_score = float(np.mean(all_scores))
                            self.reward_history[agent_id].append(mean_score)
                            print(f"[Evolution] {agent_id}: problem_gen score = {mean_score:.4f}")
            except Exception as e:
                print(f"[Evolution] Problem generation failed, skipping: {e}")

        # Step 1: Compute fitness
        fitness_scores = self.selector.compute_fitness(dict(self.reward_history))
        print(f"[Evolution] Fitness scores: {fitness_scores}")

        # Step 2: Group agents by population
        agent_list_by_pop = self.population_mgr.build_agent_list_by_pop(
            agent_list, agent_configs
        )
        print(f"[Evolution] Populations: {list(agent_list_by_pop.keys())}")

        if self.mode == "shared_sft":
            selected_by_pop = {key: [(aid, agent, fitness_scores[aid]) for aid, agent in group]
                               for key,group in agent_list_by_pop.items()}
        elif self.mode == "random":
            from marti.capo import random_survivors
            selected_by_pop = random_survivors(agent_list_by_pop, fitness_scores, self.args.seed, step)

        elif getattr(self.args, "capo_variant", "original") in ("A","B"):
            from marti.capo import survivors
            if self.merger.weight_strategy != "fitness_proportional":
                raise ValueError("marginal contribution weighting required")
            selected_by_pop = survivors(self.coverage_window, agent_list_by_pop)
        else:
            selected_by_pop = self.selector.select_per_population(
                agent_list, agent_list_by_pop, fitness_scores)
        for pop_name, selected in selected_by_pop.items():
            names = [(aid, f"{score:.4f}") for aid, _, score in selected]
            print(f"[Evolution] {pop_name} selected: {names}")

        # Step 4: Collect best trajectories for SFT
        from marti.capo import best_by_question
        best_trajectories = best_by_question(
            (row for step_rows in self.experience_history for row in step_rows),
            self.trajectory_collector.correct_threshold if self.trajectory_collector.require_correct else -float("inf"))
        print(f"[Evolution] Collected {len(best_trajectories)} best trajectories")

        if self.mode != "no_sft" and getattr(self.args, "rollout_limit", None) == 9 and not best_trajectories:
            raise RuntimeError("cycle check requires SFT trajectories")

        from marti.capo import stream_seed
        trace = {}
        # Step 5: Per-population evolution
        for pop_name, pop_config in self.populations_config.items():
            b = pop_config.get("agents_per_population", 2)
            selected = selected_by_pop.get(pop_name, [])
            pop_agents = agent_list_by_pop.get(pop_name, [])

            if not selected:
                raise RuntimeError(f"{pop_name}: no survivors")

            mutation_seed = stream_seed(self.args.seed, step, "mutation", pop_name)
            trace[pop_name] = dict(selected=[aid for aid,_,_ in selected],
                                   scores=[float(v) for _,_,v in selected],
                                   weights=None if self.mode=="shared_sft" else self.merger._compute_weights(selected),
                                   mutation_seed=mutation_seed if self.mode not in ("no_mutation","shared_sft") else None)
            if self.mode == "shared_sft":
                if best_trajectories:
                    import ray
                    self.sft_trainer.train_on_best_trajectories(pop_name, selected, best_trajectories)
                    for aid, agent, _ in selected:
                        # New SFT weights invalidate the saved pre-SFT master.
                        ray.get([w.reset_policy.remote(aid) for w in agent.actor_model_group._actor_handlers])
                continue

            # 5a: Model merge
            merged_weights = self.merger.merge_per_population(
                {pop_name: selected}
            )
            pop_merged = merged_weights.get(pop_name)

            if pop_merged is None:
                raise RuntimeError(f"{pop_name}: merge failed")

            fisher = None
            if self.mode != "no_mutation" and (self.perturber.noise_scaling == "approx_fisher" or
                    self.perturber.layer_selection == "top_k_layers"):
                import ray
                aid, parent, _ = max(selected, key=lambda item: item[2])
                worker = parent.actor_model_group._actor_handlers[0]
                fisher = ray.get(worker.sensitivity_snapshot.remote(aid))
                if fisher.keys() != pop_merged.keys():
                    raise RuntimeError("parent sensitivity and merged adapter keys differ")

            # 5c: Gaussian perturbation + reproduction
            if self.mode == "no_mutation":
                from copy import deepcopy
                offspring = [deepcopy(pop_merged) for _ in range(b)]
            else:
                import torch
                generator = torch.Generator().manual_seed(mutation_seed)
                offspring = self.perturber.reproduce(pop_merged, fisher_accum=fisher, generator=generator)
                trace[pop_name]["mutation"] = dict(self.perturber.last_selection,
                    scaling=self.perturber.noise_scaling,selection=self.perturber.layer_selection)
                if fisher is not None:
                    trace[pop_name]["sensitivity_source"] = aid
            print(f"[Evolution] {pop_name}: Generated {len(offspring)} offspring")

            # 5d: Population replacement (load perturbed weights into agents)
            new_pop_agents = self.population_mgr.rebuild_population(
                pop_name, offspring, pop_agents, b
            )
            print(f"[Evolution] {pop_name}: Rebuilt population ({len(new_pop_agents)} agents)")

            # 5e: SFT on best trajectories (fine-tune offspring before next RL cycle)
            if self.mode != "no_sft" and best_trajectories:
                self.sft_trainer.train_on_best_trajectories(
                    pop_name, [(aid, a, None) for aid, a in new_pop_agents], best_trajectories
                )

        # Step 6: Clear experience history (keep it fresh)
        self.experience_history = []

        # Step 7: Log and save
        self._log_evolution(fitness_scores, selected_by_pop, step)
        self._save_evolution_checkpoint(fitness_scores, step, trace)

        print(f"[Evolution] Cycle #{self.evolution_step} complete\n")
        return agent_list

    def _log_evolution(
        self,
        fitness_scores: Dict[str, float],
        selected_by_pop: Dict[str, List[Tuple]],
        step: int,
    ):
        """Log evolution metrics."""
        if not getattr(self.args, "evolution_log_fitness", True):
            return

        log_data = {
            "evolution/cycle": self.evolution_step,
            "evolution/step": step,
        }

        # Per-agent fitness
        for agent_id, score in fitness_scores.items():
            log_data[f"evolution/fitness/{agent_id}"] = score

        # Population stats
        for pop_name, selected in selected_by_pop.items():
            scores = [s for _, _, s in selected]
            log_data[f"evolution/{pop_name}/selected_mean"] = np.mean(scores) if scores else 0
            log_data[f"evolution/{pop_name}/selected_max"] = np.max(scores) if scores else 0
            log_data[f"evolution/{pop_name}/num_selected"] = len(selected)

        print(f"[Evolution] Log: {log_data}")

    def _save_evolution_checkpoint(
        self,
        fitness_scores: Dict[str, float],
        step: int,
        trace: dict,
    ):
        """Save evolution metadata checkpoint."""
        checkpoint = {
            "evolution_step": self.evolution_step,
            "global_step": step,
            "populations": trace,
            "mode": self.mode,
            "merge": self.merger.method,
            "ties_density": self.merger.density if self.merger.method=="ties" else None,
            "fitness_scores": fitness_scores,
            "reward_history": {k: list(v) for k, v in self.reward_history.items()},
        }

        path = os.path.join(
            self.save_dir, f"evolution_step_{step}.json"
        )
        try:
            with open(path, "w") as f:
                json.dump(checkpoint, f, indent=2, default=str)
        except Exception as e:
            raise RuntimeError("could not preserve evolution trace") from e
