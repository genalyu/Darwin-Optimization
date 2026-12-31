"""Predeclared training populations and evaluation slots for the scaling sweep."""
LAYOUTS = {(2, 3), (2, 4), (2, 5), (2, 6), (3, 3), (4, 3)}


def evaluation_slots(p, n):
    if p==1 and n in (1,3):
        return tuple(range(n))
    if (p, n) not in LAYOUTS:
        raise ValueError("unknown scaling condition")
    return tuple(group*n + slot for group in range(2) for slot in range(3))


def configure_layout(cfg):
    p, n = cfg.population_count, cfg.agents_per_population
    evaluation_slots(p, n)
    if (p, n) == (2, 3):
        return
    if p==1:
        if cfg.capo_variant not in ("original","grpo","reinforce","reinforce_baseline"):
            raise ValueError("unsupported single-population estimator")
        modes = ("none",) if n==1 else ("none","full")
        if cfg.evolution_mode not in modes or cfg.evolution_enabled!=(cfg.evolution_mode=="full"):
            raise ValueError("invalid single-population evolution")
    elif cfg.capo_variant != "original" or cfg.evolution_mode != "full" or not cfg.evolution_enabled:
        raise ValueError("scaling uses the original estimator and full evolution")
    cfg.agents = [{f"agent-{i}": dict(population=f"group{i//n}", pretrain=cfg.default_agent.pretrain)}
                  for i in range(p*n)]
    cfg.gaussian_noise_levels = [0.01*(i % 3) for i in range(n)]

def validation_draws(p,n):
    """Indices into training policies, one per output in the six-output budget."""
    policies=evaluation_slots(p,n)
    return tuple(i for i in policies for _ in range(6//len(policies)))
