# Darwin Optimization: Training Agent Populations Guided by the Theory of Evolution

> **Paper**: *Darwin Optimization: Training Agent Populations Guided by the Theory of Evolution*

<p align="center">
  <img src="assets/fig1_comparison.png" width="80%" />
</p>

This repository contains the official implementation of **Darwin Optimization (DO)**, a co-evolutionary training framework for populations of agents. DO draws inspiration from the Darwinian Theory of Evolution to train agent populations through two complementary components:

<p align="center">
  <img src="assets/fig3_capo.png" width="80%" />
</p>
1. Cross-Agent Policy Optimization (CAPO) — a critic-free advantage estimator with three hierarchical normalization levels that simulate individual variation (L3, response-level), intra/inter-species competition (L2, agent-level), and environmental adaptation (L1, task-level). CAPO generalizes existing methods: setting parameters recovers GRPO, REINFORCE++, and other algorithms as special cases.

<p align="center">
  <img src="assets/fig2_overview.png" width="80%" />
</p>
2. Population-level Co-Evolutionary Cycle — every e RL training steps, populations undergo natural selection (top-$k$ survival), mutual aid (SFT on elite responses), reproduction (fitness-weighted SLERP merging), and mutation (structured Gaussian perturbation). These operators maintain population diversity and prevent entropy collapse.


**Key results** (Qwen-2.5-3B, MATH-500): DO achieves 56.7% accuracy, outperforming GRPO + Co-Evol by 2.3 points and the best existing framework (CAPO + WARP) by 1.8 points. DO also demonstrates superior out-of-distribution generalization, with an OOD/ID improvement ratio of 0.85 compared to 0.60 for CAPO + CoMAS.

## Overview

### CAPO: Three-Level Advantage

Standard RL algorithms compare responses within a single group. CAPO adds two more levels of comparison in multi-agent, multi-task settings:

```
L3 (Response-level):  Compare k responses within the same (task, agent) group
L2 (Agent-level):     Compare all agents' responses on the same task
L1 (Task-level):      Compare all tasks' responses on the same agent.
```

Each level applies `(x - mean) / std` within its scope:

| Level | Scope | Where computed |
|-------|-------|---------------|
| L3 | Same (task, agent), k responses | Controller (per-rank) |
| L2 | Same task, all agents | Controller (per-rank) |
| L1 | Same agent, all tasks, all responses | `replay_buffer.normalize()` (cross-rank `all_reduce`) |

**Special cases:**
- `k=1`: L3 skipped (adv3 = raw reward)
- `n=1` (single agent): L2 skipped (adv2 = adv3)
- `m=1` (single task): L1 = L2

**Degeneracy:**
- n=1, k=1, m>1 → REINFORCE++ (only task-level comparison)
- m=1, n=1, k>1 → GRPO (only response-level comparison)

### Evolutionary Ecosystem

Every `e` RL steps, trigger an evolution cycle:

```
RL training (e steps)
  │
  ├─ 1. Compute fitness: mean reward over last f steps
  ├─ 2. Natural selection: top-k agents per population survive
  ├─ 3. SFT on best RL trajectories (self-generated data)
  ├─ 4. Model merge: fuse top-k agents' weights
  ├─ 5. Gaussian perturbation: generate offspring with varying noise
  └─ 6. Population replacement: offspring replace old agents
```

**Population structure:** `a` populations × `b` agents per population. Each population shares a base model architecture but diverges through training and perturbation.

**Perturbation** has two independent dimensions:

| Dimension | Options |
|-----------|---------|
| **Layer Selection** | `all`, `skip_infra` (skip embed/norm), `top_k_layers`, `deep_only` |
| **Noise Scaling** | `param_std`, `approx_fisher` (1/√F from gradient EMA), `uniform` |

`noise_levels[0]` must be `0.0` — this elite individual preserves the best solution without mutation.

## Architecture

```
train.py (Hydra entry)
  │
  └─ MultiAgentController
       │
       ├─ MultiAgentWorld → vLLM generate → auto_verify → rewards
       │
       ├─ _compute_CAPO_advantages()   [Controller, per-rank]
       │    ├─ L3: (r - mean) / std   within (task, agent)
       │    └─ L2: (adv3 - mean) / std  across agents per task
       │
       ├─ ExperienceMaker.process_experiences()  [Worker, per-agent]
       │    └─ Read pre-computed advantages
       │
       ├─ PPOTrainer.fit()
       │    ├─ compute_reward() → place at EOS token
       │    ├─ get_cumulative_returns() → broadcast (gamma=1)
       │    └─ replay_buffer.normalize()  [cross-rank all_reduce]
       │         └─ L1: (adv - mean) / std across all tasks
       │
       └─ EvolutionaryEcosystem (every e steps)
            ├─ NaturalSelector → top-k per population
            ├─ EvolutionSFT → train on best RL trajectories
            ├─ ModelMerger → linear / slerp / ties
            ├─ GaussianPerturber → noise_levels × layer_selection × noise_scaling
            └─ PopulationManager → replace agents with offspring
```

## Quick Start

All examples use `CAPO_evo.yaml` as base config. Vary evolution and algorithm via command-line overrides:

### CAPO + Evolution (full)

```bash
python -m marti.cli.commands.train --config-name CAPO_evo
```

### CAPO without Evolution

```bash
python -m marti.cli.commands.train \
  --config-name CAPO_evo \
  evolution_enabled=false
```

### GRPO (no evolution)

```bash
python -m marti.cli.commands.train \
  --config-name CAPO_evo \
  advantage_estimator=group_norm \
  evolution_enabled=false
```

### REINFORCE++ (no evolution)

```bash
python -m marti.cli.commands.train \
  --config-name CAPO_evo \
  advantage_estimator=reinforce_baseline \
  evolution_enabled=false
```

### PPO/GAE (no evolution)

```bash
python -m marti.cli.commands.train \
  --config-name CAPO_evo \
  advantage_estimator=gae \
  evolution_enabled=false
```

### Evolution with different perturbation strategies

```bash
# Skip embedding/norm layers, use Fisher-based noise scaling
python -m marti.cli.commands.train \
  --config-name CAPO_evo \
  perturbation_layer_selection=skip_infra \
  perturbation_noise_scaling=approx_fisher

# Only perturb deep layers, uniform noise
python -m marti.cli.commands.train \
  --config-name CAPO_evo \
  perturbation_layer_selection=deep_only \
  perturbation_noise_scaling=uniform
```

## Configuration

### Config files

| File | Purpose |
|------|---------|
| `default.yaml` | All default parameters (~200) |
| `CAPO_evo.yaml` | CAPO + evolution (primary config) |

`CAPO_evo.yaml` inherits from `default.yaml` via Hydra's `defaults: [default, _self_]`. All parameters can be overridden on the command line.

### Key parameters

#### Core

| Parameter | Default | Description |
|-----------|---------|-------------|
| `advantage_estimator` | `"CAPO"` | `CAPO` / `group_norm` / `reinforce_baseline` / `gae` |
| `n_samples_per_prompt` (k) | `4` | Responses per (task, agent) pair |
| `gamma` | `1` | Discount factor (1 = no discount, standard for LLM generation) |

#### Evolution

| Parameter | Default | Description |
|-----------|---------|-------------|
| `evolution_enabled` | `true` | Master switch. `false` = standard RL (no evolution) |
| `evolution_interval` (e) | `20` | RL steps between evolution cycles |
| `fitness_lookback_steps` (f) | `3` | Steps to average for fitness computation |
| `selection_top_k` | `2` | Surviving agents per population |
| `num_offspring_per_population` | `3` | Offspring per population |
| `gaussian_noise_levels` | `[0.0, 0.01, 0.02]` | Noise std per offspring (first must be 0.0) |
| `model_merge_method` | `"linear"` | `linear` / `slerp` / `ties` |
| `model_merge_weights` | `"fitness_proportional"` | `uniform` / `fitness_proportional` |

#### Perturbation

| Parameter | Default | Description |
|-----------|---------|-------------|
| `perturbation_layer_selection` | `"all"` | `all` / `skip_infra` / `top_k_layers` / `deep_only` |
| `perturbation_noise_scaling` | `"param_std"` | `param_std` / `approx_fisher` / `uniform` |
| `perturbation_top_k` | `10` | Layers to select in `top_k_layers` mode |
| `perturbation_fisher_decay` | `0.9` | EMA decay for Fisher approximation |

#### Population

Defined in `CAPO_evo.yaml`:

```yaml
populations:
  - name: "qwen7b"
    base_model: "/mnt/user/model/qwen2.5-7b-instruct"
    agents_per_population: 2
  - name: "llama8b"
    base_model: "/mnt/user/model/llama-3-8b-instruct"
    agents_per_population: 2
```

## Project Structure

```
marti/
├── cli/                          # Entry point & configs
│   ├── commands/train.py         # Hydra entry
│   └── configs/*.yaml            # Configuration files
├── controllers/                  # Training orchestration
│   ├── base_controller.py        # Single-agent controller + fit() loop
│   └── multi_agent_controller.py # Multi-agent + CAPO advantage + evolution hooks
├── trainers/                     # RL training logic
│   ├── experience_maker.py       # Advantage computation (all estimators)
│   ├── replay_buffer.py          # Buffer + normalize() (L1 for CAPO)
│   └── ppo/
│       ├── trainer.py            # PPO training loop
│       └── actor.py              # Actor Ray worker + weight sync
├── worlds/                       # Environment & trajectory generation
│   ├── base_world.py             # Samples dataclass + generate_samples()
│   ├── multi_agent_world.py      # Multi-agent sample generation
│   └── workflows/                # Interaction patterns
├── models/                       # Model definitions
│   ├── actor.py                  # HuggingFace CausalLM + LoRA + DeepSpeed
│   ├── model_utils.py            # KL, reward, masking
│   └── vllm/                     # vLLM engine integration
├── verifiers/                    # Reward & verification
│   ├── auto_verify.py            # Route to math/coding/science verifiers
│   └── auto_reward_alloc.py     # Multi-agent reward allocation
├── evolution/                    # Evolutionary ecosystem
│   ├── ecosystem.py              # Orchestrator (full evolution cycle)
│   ├── selection.py              # Natural selection (top-k per population)
│   ├── model_merge.py            # Weight merging (linear / slerp / ties)
│   ├── perturbation.py           # Gaussian perturbation (layer × noise)
│   ├── population.py             # Population management & weight loading
│   ├── trajectory_collector.py   # Collect best RL trajectories for SFT
│   ├── problem_generator.py      # Self-evolution (agents generate problems)
│   └── evolution_sft.py          # SFT on RL best trajectories
├── data/                         # Data loading
└── helpers/                      # Utilities & distributed training

maslab/                           # Evaluation benchmark (independent of marti)
├── datasets/                     # GSM8K, MATH-500, HumanEval, etc.
├── methods/                      # 15+ MAS baselines
├── inference.py                  # Run inference
└── evaluation.py                 # Score results

scripts/
└── evaluate_model.sh             # Evaluation launch script
```

## Evaluation (maslab)

After training, evaluate with the `maslab` benchmark:

```bash
# Inference (start a vLLM server first, then point maslab at it)
python maslab/inference.py \
  --method_name cot \
  --test_dataset_name GSM8K \
  --model_name qwen2.5-3b \
  --model_api_url http://localhost:8000/v1

# Evaluation
python maslab/evaluation.py \
  --result_file results/GSM8K/cot/qwen2.5-3b_infer.jsonl \
  --dataset GSM8K
```

`maslab` is fully independent of `marti` — it only requires an OpenAI-compatible API endpoint.
