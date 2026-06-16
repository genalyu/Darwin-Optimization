"""
Gaussian Perturbation for offspring model generation.

Creates diversity in the population by adding controlled noise to merged weights.
The noise_levels list MUST start with 0.0 (the stable, unperturbed copy).

Design rationale:
  - noise=0 guarantees the population never loses the current best solution
    (similar to elitism in evolutionary algorithms)
  - Increasing noise levels provide different degrees of exploration
  - Like conservative mutation in biology: core abilities preserved while
    trying new directions
"""
from copy import deepcopy
from typing import Dict, List

import torch


class GaussianPerturber:
    """
    Generate offspring models via Gaussian perturbation.

    For each offspring i:
      w_offspring = w_merged + noise_levels[i] * N(0, std(w_merged))

    noise_levels[0] MUST be 0.0 (the stable baseline individual).
    """

    def __init__(self, args):
        self.noise_levels = getattr(args, "gaussian_noise_levels", [0.0, 0.01, 0.02])
        assert len(self.noise_levels) > 0, "gaussian_noise_levels must not be empty"
        assert self.noise_levels[0] == 0.0, (
            "First element of gaussian_noise_levels must be 0.0 "
            "(stable baseline individual)"
        )

    def reproduce(
        self,
        merged_weights: Dict[str, torch.Tensor],
        num_offspring: int = None,
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Create offspring from merged model via Gaussian perturbation.

        Args:
            merged_weights: the merged state dict from ModelMerger
            num_offspring: if specified, overrides len(noise_levels)

        Returns:
            List of offspring state dicts.
            offspring[0] is always an exact copy (noise=0).
        """
        if num_offspring is not None and num_offspring != len(self.noise_levels):
            # Adjust noise_levels to match num_offspring
            levels = list(self.noise_levels)
            while len(levels) < num_offspring:
                # Add incrementally larger noise
                levels.append(levels[-1] + 0.01)
            levels = levels[:num_offspring]
        else:
            levels = self.noise_levels

        offspring_list = []

        for idx, noise_std in enumerate(levels):
            if noise_std == 0.0:
                # Exact copy: no perturbation
                offspring_list.append(deepcopy(merged_weights))
            else:
                offspring_weights = {}
                for name, param in merged_weights.items():
                    if param.numel() > 1:
                        param_std = param.float().std().item()
                    else:
                        param_std = 1.0

                    noise = torch.randn_like(param.float()) * noise_std * param_std
                    offspring_weights[name] = (param.float() + noise).to(param.dtype)

                offspring_list.append(offspring_weights)

        return offspring_list
