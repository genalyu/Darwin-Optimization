"""
Model Merging strategies for evolutionary fusion.

Supports:
  - Linear (weighted average, uniform or fitness-proportional)
  - SLERP (spherical linear interpolation, pairwise applied)
  - TIES (TIES-Merging: trim, elect sign, merge)

All methods use the same weight strategy: uniform or fitness_proportional.
"""
import math
import torch
from typing import Dict, List, Tuple, Optional


class ModelMerger:
    """
    Per-population model merging.

    For each population:
    1. Collect state dicts from top-k selected agents
    2. Compute merge weights (uniform or fitness-proportional)
    3. Merge using the specified method
    """

    def __init__(self, args):
        self.args = args
        self.method = getattr(args, "model_merge_method", "linear")
        self.weight_strategy = getattr(args, "model_merge_weights", "fitness_proportional")

        self.anchors = {}
        self.density = getattr(args, "ties_density", 0.2)
        if not 0 < self.density <= 1:
            raise ValueError("invalid TIES retention fraction")

    def capture_initial(self, agents):
        """Save the common, pre-RL LoRA origin of each population once."""
        if self.method != "ties":
            return
        if self.anchors:
            raise RuntimeError("TIES origin already captured")
        for agent in agents:
            pop = agent.population_id
            state = agent.adapter_state
            if not state:
                raise ValueError("missing initial adapter")
            if pop not in self.anchors:
                self.anchors[pop] = {k:v.detach().cpu().clone() for k,v in state.items()}
            else:
                origin = self.anchors[pop]
                if state.keys()!=origin.keys() or any(not torch.equal(state[k],v) for k,v in origin.items()):
                    raise ValueError("TIES requires a common population origin")

    def merge_per_population(
        self,
        selected_agents_by_pop: Dict[str, List[Tuple]],
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Merge weights of selected agents for each population.

        Args:
            selected_agents_by_pop: {pop_name: [(agent_id, agent, score), ...]}

        Returns:
            {pop_name: merged_state_dict}
        """
        merged = {}

        for pop_name, selected in selected_agents_by_pop.items():
            if len(selected) == 0:
                continue
            if len(selected) == 1:
                # Only one agent: no merge needed
                _, agent, _ = selected[0]
                merged[pop_name] = self._collect_agent_state_dict(agent)
                continue

            state_dicts = []
            for agent_id, agent, score in selected:
                sd = self._collect_agent_state_dict(agent)
                state_dicts.append(sd)

            weights = self._compute_weights(selected)
            merged[pop_name] = self._merge(state_dicts, weights, pop_name)

        return merged

    def _collect_agent_state_dict(self, agent) -> Dict[str, torch.Tensor]:
        """
        Collect state dict from an agent's actor model.

        Handles DeepSpeed ZeRO: gathers parameters if ZeRO-3.
        """
        if getattr(agent, "adapter_state", None) is not None:
            return {k: v.clone() for k, v in agent.adapter_state.items()}
        state_dict = {}

        if agent.actor_model_group is None:
            return state_dict

        # Get the first worker's model (all workers have same params)
        workers = agent.actor_model_group._actor_handlers
        if not workers:
            return state_dict

        import ray
        # Remote call to collect state dict from the worker
        sd_ref = workers[0].get_state_dict.remote()
        state_dict = ray.get(sd_ref)

        return state_dict

    def _compute_weights(self, selected_agents: List[Tuple]) -> List[float]:
        """Compute merge weights based on strategy."""
        n = len(selected_agents)
        if n == 0:
            return []

        if self.weight_strategy == "uniform":
            return [1.0 / n] * n
        elif self.weight_strategy == "fitness_proportional":
            scores = [score for _, _, score in selected_agents]
            total = sum(scores)
            if total <= 0:
                return [1.0 / n] * n
            # Shift scores to be positive if needed
            min_score = min(scores)
            if min_score < 0:
                scores = [s - min_score + 1e-8 for s in scores]
                total = sum(scores)
            return [s / total for s in scores]
        else:
            return [1.0 / n] * n

    def _merge(
        self,
        state_dicts: List[Dict[str, torch.Tensor]],
        weights: List[float],
        population=None,
    ) -> Dict[str, torch.Tensor]:
        """Dispatch to the appropriate merge method."""
        if self.method == "linear":
            return self._linear_merge(state_dicts, weights)
        elif self.method == "slerp":
            return self._slerp_merge(state_dicts, weights)
        elif self.method == "ties":
            return self._ties_merge(state_dicts, weights, self.anchors[population])
        else:
            raise ValueError(f"Unknown merge method: {self.method}")

    def _linear_merge(
        self,
        state_dicts: List[Dict[str, torch.Tensor]],
        weights: List[float],
    ) -> Dict[str, torch.Tensor]:
        """Weighted average of all parameters."""
        merged = {}
        for key in state_dicts[0]:
            tensors = [sd[key].float() for sd in state_dicts]
            merged[key] = sum(w * t for w, t in zip(weights, tensors)).to(
                state_dicts[0][key].dtype
            )
        return merged

    def _slerp_merge(
        self,
        state_dicts: List[Dict[str, torch.Tensor]],
        weights: List[float],
    ) -> Dict[str, torch.Tensor]:
        """
        Spherical linear interpolation, applied pairwise.
        For >2 models: merge first two, then merge result with third, etc.
        """
        def slerp(v0: torch.Tensor, v1: torch.Tensor, t: float) -> torch.Tensor:
            """SLERP between two tensors."""
            orig_shape = v0.shape
            v0_flat = v0.flatten().float()
            v1_flat = v1.flatten().float()

            norm0 = torch.norm(v0_flat)
            norm1 = torch.norm(v1_flat)

            if norm0 < 1e-12 or norm1 < 1e-12:
                # Degenerate case: fall back to linear interpolation
                return ((1 - t) * v0_flat + t * v1_flat).reshape(orig_shape).to(v0.dtype)

            cos_omega = torch.dot(v0_flat, v1_flat) / (norm0 * norm1)
            cos_omega = cos_omega.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
            omega = torch.acos(cos_omega)

            if omega.abs() < 1e-6:
                # Nearly parallel: fall back to linear
                return ((1 - t) * v0_flat + t * v1_flat).reshape(orig_shape).to(v0.dtype)

            sin_omega = torch.sin(omega)
            result = (
                torch.sin((1 - t) * omega) / sin_omega * v0_flat
                + torch.sin(t * omega) / sin_omega * v1_flat
            )
            return result.reshape(orig_shape).to(v0.dtype)

        merged = {k: v.clone() for k, v in state_dicts[0].items()}
        cumulative_weight = weights[0]

        for i in range(1, len(state_dicts)):
            cumulative_weight += weights[i]
            t = weights[i] / cumulative_weight
            merged = {
                key: slerp(merged[key], state_dicts[i][key], t)
                for key in merged
            }

        return merged

    def _ties_merge(self, state_dicts, weights, origin):
        """Per-tensor trimming, weighted sign election, then disjoint averaging."""
        if any(sd.keys()!=origin.keys() for sd in state_dicts):
            raise ValueError("TIES keys differ from origin")
        merged = {}
        for key, base in origin.items():
            if any(sd[key].shape!=base.shape for sd in state_dicts):
                raise ValueError("TIES shape mismatch")
            delta = torch.stack([(sd[key].float()-base.float()).flatten() for sd in state_dicts])
            keep = math.ceil(self.density*delta.shape[1])
            indices = delta.abs().topk(keep,dim=1,sorted=False).indices
            trimmed = torch.zeros_like(delta).scatter_(1,indices,delta.gather(1,indices))
            w = delta.new_tensor(weights)[:,None]
            elected = (w*trimmed).sum(0).sign()
            agree = (trimmed.sign()==elected) & (trimmed!=0)
            mass = (w*agree).sum(0)
            offset = (w*trimmed*agree).sum(0)/mass.clamp_min(1e-12)
            merged[key] = (base.float()+offset.view_as(base)).to(base.dtype)
        return merged
