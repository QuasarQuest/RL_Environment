"""Structured config schemas for Hydra.

Dataclasses define *types and structure only* — no hardcoded defaults.
All values live in ``configs/*.yaml``. Hydra populates these at runtime.

Adding a new algorithm
-----------------------
1. Add a ``FooConfig`` dataclass here.
2. Register it in ``ConfigStore`` below.
3. Add ``configs/foo/default.yaml``.
4. Wire it into ``algos.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from env.atb_env import PROJECT_ROOT


def resolve_config_path(stage: int) -> str:
    """Return the absolute path to the Bevy world config for *stage*."""
    path = PROJECT_ROOT / "assets" / "world" / f"config_stage{stage}.ron"
    if not path.exists():
        raise FileNotFoundError(f"World config not found for stage {stage}: {path}")
    return str(path)


# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------

@dataclass
class PpoConfig:
    n_steps: int = MISSING
    batch_size: int = MISSING
    n_epochs: int = MISSING
    gamma: float = MISSING
    gae_lambda: float = MISSING
    learning_rate: float = MISSING
    learning_rate_final: float = MISSING
    clip_range: float = MISSING
    clip_range_final: float = MISSING
    ent_coef: float = MISSING
    ent_coef_final: float = MISSING
    vf_coef: float = MISSING
    max_grad_norm: float = MISSING
    target_kl: float = MISSING
    # pi/vf head depth. [64] is lean and converges fast for the single-agent gold
    # rush; raise it if the richer item set ever needs more head capacity.
    net_arch_pi: list[int] = field(default_factory=lambda: [64])
    net_arch_vf: list[int] = field(default_factory=lambda: [64])


@dataclass
class EnvConfig:
    stage: int = MISSING
    n_envs: int = MISSING
    seed: int | None = None
    max_episode_steps: int | None = None
    clip_obs: float = 10.0
    normalize_obs: bool = MISSING
    normalize_reward: bool = MISSING

    # Explicit world .ron to use instead of assets/world/config_stage{stage}.ron — for
    # experiments on world/reward parameters (e.g. a variant with another option_gamma).
    world_config: str | None = None

    @property
    def config_path(self) -> str:
        if self.world_config is not None:
            p = Path(self.world_config).expanduser()
            if not p.is_absolute() and not p.exists():
                candidate = PROJECT_ROOT / p
                if candidate.exists():
                    return str(candidate)
            return str(p)
        return resolve_config_path(self.stage)


@dataclass
class TrainConfig:
    run_name: str = MISSING
    algo: str = MISSING
    total_timesteps: int = MISSING
    checkpoint_freq: int = MISSING
    eval_freq: int = MISSING
    eval_episodes: int = MISSING
    device: str = MISSING
    resume: str | None = None        # optional resume path
    # Regenerate this run's plots every N env steps during training (0 = only at
    # stage end). Non-blocking; see callbacks/plotting.py.
    plot_freq: int = 0
    # Extractor speed flags (network/extractor.py): bf16 autocast and NHWC convs on
    # CUDA. No-ops on CPU. amp changes numerics slightly (A/B-checked against fp32).
    amp: bool = True
    channels_last: bool = True
    # Evaluation maps are seeded eval_seed + i (fixed across evaluations and runs,
    # disjoint from training seeds in practice); eval_best is selected by the mean
    # game score of `eval_select` ∈ {"sampled", "deterministic"} play.
    eval_seed: int = 1_000_000
    eval_select: str = "sampled"


# ---------------------------------------------------------------------------
# Root config
# ---------------------------------------------------------------------------

@dataclass
class ATBConfig:
    """Root structured config. Hydra composes this from YAML groups."""
    train: TrainConfig = MISSING
    ppo: PpoConfig = MISSING
    env: EnvConfig = MISSING


# ---------------------------------------------------------------------------
# Optuna search space — one per algorithm, tune.py only, not Hydra-driven
# ---------------------------------------------------------------------------

@dataclass
class TuneConfig:
    n_trials: int = 50
    n_timesteps: int = 500_000
    stage: int = 1
    pruning: bool = True
    lr_min: float = 1e-5
    lr_max: float = 5e-4
    clip_range_min: float = 0.1
    clip_range_max: float = 0.3
    ent_coef_min: float = 0.01
    ent_coef_max: float = 0.1
    # gamma is not searched — it is pinned to the RON's option_gamma (see tune.py).
    gae_lambda_min: float = 0.9
    gae_lambda_max: float = 0.99
    # Include the production values (configs/ppo/default.yaml: 2048 / 4) so the
    # search space covers what training actually runs.
    batch_size_opts: list[int] = field(default_factory=lambda: [512, 1024, 2048])
    n_epochs_opts: list[int] = field(default_factory=lambda: [4, 8, 12])


# ---------------------------------------------------------------------------
# ConfigStore registration
# ---------------------------------------------------------------------------

def register_configs() -> None:
    """Call once at process startup (done in train.py / tune.py)."""
    cs = ConfigStore.instance()
    cs.store(name="atb_config", node=ATBConfig)
    cs.store(group="ppo", name="schema", node=PpoConfig)
    cs.store(group="env", name="schema", node=EnvConfig)
