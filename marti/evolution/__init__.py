"""
Evolutionary Ecosystem for Multi-Agent REINFORCE*

Three-level metaphor:
  Level 3 (Response) -> Individual self
  Level 2 (Agent)    -> Intra/inter-species competition
  Level 1 (Task)     -> Different environments

Evolutionary cycle:
  1. RL training (e steps)
  2. Compute fitness (last f steps)
  3. Natural selection: top-k per population
  4. Collect best RL trajectories -> SFT
  5. Model merge (per population)
  6. Gaussian perturbation + reproduction
  7. Population replacement
  8. Iterate
"""

from marti.evolution.ecosystem import EvolutionaryEcosystem
from marti.evolution.selection import NaturalSelector
from marti.evolution.model_merge import ModelMerger
from marti.evolution.perturbation import GaussianPerturber
from marti.evolution.population import PopulationManager
from marti.evolution.trajectory_collector import TrajectoryCollector
from marti.evolution.problem_generator import ProblemGenerator
from marti.evolution.evolution_sft import EvolutionSFT

__all__ = [
    "EvolutionaryEcosystem",
    "NaturalSelector",
    "ModelMerger",
    "GaussianPerturber",
    "PopulationManager",
    "TrajectoryCollector",
    "ProblemGenerator",
    "EvolutionSFT",
]
