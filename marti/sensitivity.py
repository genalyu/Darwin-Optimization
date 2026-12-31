"""Squared actor-loss gradient EMA for a single adapter and generation."""
import torch


class Sensitivity:
    def __init__(self, decay):
        if not 0 <= decay < 1:
            raise ValueError("invalid EMA decay")
        self.decay = decay
        self.values = {}
        self.steps = 0

    @torch.no_grad()
    def capture(self, engine, read_grad=None):
        if not engine.is_gradient_accumulation_boundary():
            return
        if read_grad is None:
            from deepspeed.utils import safe_get_full_grad as read_grad
        # All DP ranks must enter each gather. Only rank zero retains the EMA.
        seen = set()
        for name, param in engine.module.named_parameters():
            if not param.requires_grad:
                continue
            key = name.replace(".default.", ".")
            grad = read_grad(param)
            if grad is None or key in seen:
                raise RuntimeError(f"missing or ambiguous gradient for {key}")
            seen.add(key)
            if engine.global_rank == 0:
                g = grad.detach().float()
                if key not in self.values:
                    self.values[key] = torch.zeros_like(g)
                self.values[key].mul_(self.decay).addcmul_(g, g, value=1-self.decay)
        if not seen or (engine.global_rank == 0 and self.values.keys() != seen):
            raise RuntimeError("trainable parameters missing or changed")
        self.steps += 1

    def snapshot(self):
        if not self.steps or not self.values:
            raise RuntimeError("no actor gradients recorded")
        return {k: v.cpu().clone() for k,v in self.values.items()}
