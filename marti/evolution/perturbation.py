"""
Gaussian Perturbation for offspring model generation.

Two independent dimensions:
  1. Layer Selection: which parameters to perturb
     - all:            perturb everything
     - skip_infra:     skip embedding and layernorm, only perturb attention/MLP
     - top_k_layers:   only perturb the k least gradient-sensitive layers
     - deep_only:      only perturb the second half of layers (deep layers)

  2. Noise Scaling: how to scale noise per parameter
     - param_std:      noise ∝ param.std()  (current default)
     - approx_fisher:  noise ∝ 1/√(EMA of grad²)  (Fisher approximation)
     - uniform:        same noise magnitude for all params (baseline)

The noise_levels list MUST start with 0.0 (the stable, unperturbed copy).
"""
import re
from copy import deepcopy
from typing import Dict, List, Optional

import torch


class GaussianPerturber:
    """
    Generate offspring models via Gaussian perturbation.

    For each offspring i:
      w_offspring = w_merged + noise_levels[i] * scale * N(0, 1)

    where scale depends on the noise_scaling strategy.
    noise_levels[0] MUST be 0.0 (the stable baseline individual).
    """

    def __init__(self, args):
        self.noise_levels = getattr(args, "gaussian_noise_levels", [0.0, 0.01, 0.02])
        self.layer_selection = getattr(args, "perturbation_layer_selection", "all")
        self.noise_scaling = getattr(args, "perturbation_noise_scaling", "param_std")
        self.top_k = getattr(args, "perturbation_top_k", 10)
        self.fisher_decay = getattr(args, "perturbation_fisher_decay", 0.9)

        assert len(self.noise_levels) > 0, "gaussian_noise_levels must not be empty"
        assert self.noise_levels[0] == 0.0, (
            "First element of gaussian_noise_levels must be 0.0 "
            "(stable baseline individual)"
        )

    def reproduce(
        self,
        merged_weights: Dict[str, torch.Tensor],
        fisher_accum: Optional[Dict[str, torch.Tensor]] = None,
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Create offspring from merged model via Gaussian perturbation.

        Args:
            merged_weights: the merged state dict from ModelMerger
            fisher_accum: EMA of squared gradients (for approx_fisher mode)

        Returns:
            List of offspring state dicts.
            offspring[0] is always an exact copy (noise=0).
        """
        # Step 1: Select which parameters to perturb
        selected_keys = self._select_layers(merged_weights)

        # Step 2: Compute noise scale for each selected parameter
        noise_scales = self._compute_noise_scales(
            merged_weights, selected_keys, fisher_accum
        )

        # Step 3: Generate offspring
        offspring_list = []
        for noise_std in self.noise_levels:
            if noise_std == 0.0:
                # Exact copy: no perturbation
                offspring_list.append(deepcopy(merged_weights))
            else:
                offspring_weights = deepcopy(merged_weights)
                for name in selected_keys:
                    param = merged_weights[name]
                    scale = noise_scales[name]
                    noise = torch.randn_like(param.float()) * noise_std * scale
                    offspring_weights[name] = (param.float() + noise).to(param.dtype)
                offspring_list.append(offspring_weights)

        return offspring_list

    # ===== Dimension 1: Layer Selection =====

    def _select_layers(
        self, state_dict: Dict[str, torch.Tensor]
    ) -> List[str]:
        """Select which parameter names to perturb."""
        if self.layer_selection == "all":
            return list(state_dict.keys())
        elif self.layer_selection == "skip_infra":
            return self._select_skip_infra(state_dict)
        elif self.layer_selection == "top_k_layers":
            return self._select_top_k_layers(state_dict)
        elif self.layer_selection == "deep_only":
            return self._select_deep_only(state_dict)
        else:
            return list(state_dict.keys())

    def _select_skip_infra(
        self, state_dict: Dict[str, torch.Tensor]
    ) -> List[str]:
        """Skip embedding and layernorm parameters. Only perturb attention/MLP."""
        skip_patterns = [
            r"embed",            # embedding layers
            r"norm",             # layernorm, rmsnorm
            r"layernorm",
            r"rmsnorm",
            r"ln_",              # common layernorm prefix
            r"bias",             # biases (usually small and stable)
        ]
        selected = []
        for name in state_dict:
            if not any(re.search(p, name, re.IGNORECASE) for p in skip_patterns):
                selected.append(name)
        return selected

    def _select_top_k_layers(
        self, state_dict: Dict[str, torch.Tensor]
    ) -> List[str]:
        """
        Select the k least gradient-sensitive layers.
        Sensitivity ≈ param.std() as proxy (no Fisher available at this point).
        Less sensitive layers are safer to perturb.
        """
        # Compute per-tensor sensitivity (std as proxy)
        sensitivities = []
        for name, param in state_dict.items():
            # Extract layer name (group params by layer)
            layer_name = self._extract_layer_name(name)
            std_val = param.float().std().item() if param.numel() > 1 else 0.0
            sensitivities.append((layer_name, std_val))

        # Group by layer and average sensitivity
        layer_sens = {}
        layer_keys = {}
        for layer_name, std_val in sensitivities:
            if layer_name not in layer_sens:
                layer_sens[layer_name] = []
                layer_keys[layer_name] = []
            layer_sens[layer_name].append(std_val)
            layer_keys[layer_name] = [
                n for n in state_dict if self._extract_layer_name(n) == layer_name
            ]

        avg_sens = {
            layer: sum(vals) / len(vals)
            for layer, vals in layer_sens.items()
        }

        # Sort by sensitivity ascending (least sensitive first)
        sorted_layers = sorted(avg_sens.items(), key=lambda x: x[1])

        # Select top-k least sensitive layers
        selected = []
        for layer, _ in sorted_layers[: self.top_k]:
            selected.extend(layer_keys.get(layer, []))

        return selected

    def _select_deep_only(
        self, state_dict: Dict[str, torch.Tensor]
    ) -> List[str]:
        """Only perturb the second half of layers (deep layers)."""
        # Find the maximum layer number
        max_layer = 0
        for name in state_dict:
            layer_num = self._extract_layer_number(name)
            if layer_num is not None:
                max_layer = max(max_layer, layer_num)

        # Select params from layers > max_layer / 2
        half = max_layer // 2
        selected = []
        for name in state_dict:
            layer_num = self._extract_layer_number(name)
            if layer_num is not None and layer_num > half:
                selected.append(name)
            elif layer_num is None:
                # Non-layer params (embed, final norm, lm_head) → include
                # deep_only still perturbs non-layer params
                selected.append(name)

        return selected

    # ===== Dimension 2: Noise Scaling =====

    def _compute_noise_scales(
        self,
        state_dict: Dict[str, torch.Tensor],
        selected_keys: List[str],
        fisher_accum: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute per-parameter noise scale based on the chosen strategy."""
        scales = {}

        for name in selected_keys:
            param = state_dict[name]

            if self.noise_scaling == "param_std":
                if param.numel() > 1:
                    scales[name] = param.float().std().item()
                else:
                    scales[name] = 1.0

            elif self.noise_scaling == "approx_fisher":
                if fisher_accum is not None and name in fisher_accum:
                    fisher_val = fisher_accum[name]
                    # noise ∝ 1/√F
                    inv_sqrt_fisher = 1.0 / (torch.sqrt(fisher_val.float()) + 1e-8)
                    scales[name] = inv_sqrt_fisher
                else:
                    # Fallback to param_std if no Fisher data
                    if param.numel() > 1:
                        scales[name] = param.float().std().item()
                    else:
                        scales[name] = 1.0

            elif self.noise_scaling == "uniform":
                scales[name] = 1.0

            else:
                # Default: param_std
                if param.numel() > 1:
                    scales[name] = param.float().std().item()
                else:
                    scales[name] = 1.0

        return scales

    # ===== Utility =====

    def _extract_layer_name(self, param_name: str) -> str:
        """Extract the layer group name from a parameter name."""
        # e.g., "model.layers.5.self_attn.q_proj.weight" → "model.layers.5"
        match = re.match(r"(.*\.layers\.\d+)", param_name)
        if match:
            return match.group(1)
        # e.g., "model.embed_tokens.weight" → "model.embed_tokens"
        parts = param_name.rsplit(".", 1)
        return parts[0] if len(parts) > 1 else param_name

    def _extract_layer_number(self, param_name: str) -> Optional[int]:
        """Extract the layer number from a parameter name."""
        # e.g., "model.layers.5.self_attn.q_proj.weight" → 5
        match = re.search(r"\.layers\.(\d+)\.", param_name)
        if match:
            return int(match.group(1))
        return None

    def update_fisher(
        self,
        fisher_accum: Dict[str, torch.Tensor],
        model,
    ) -> Dict[str, torch.Tensor]:
        """
        Update Fisher accumulation with current gradients.
        Called after each training step's backward().

        Args:
            fisher_accum: existing EMA of squared gradients
            model: the actor model (with .grad populated from backward)

        Returns:
            Updated fisher_accum
        """
        decay = self.fisher_decay

        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_sq = param.grad.data.float().pow(2)
                if name in fisher_accum:
                    fisher_accum[name] = decay * fisher_accum[name] + (1 - decay) * grad_sq
                else:
                    fisher_accum[name] = grad_sq.clone()

        return fisher_accum
