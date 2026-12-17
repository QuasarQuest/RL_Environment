"""Optuna hyperparameter search.

Runs independently of Hydra. Uses the same env factory as train.py so
tuned values transfer cleanly. Pruning via MedianPruner avoids wasting
budget on clearly bad trials.

Usage
-----
    python tune.py --stage 1 --n-trials 50 --n-timesteps 500000
    python tune.py --algo ppo --device cuda --no-pruning
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import optuna
import torch
import typer
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from rich.console import Console
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import get_device
from stable_baselines3.common.vec_env import VecNormalize

from env.batch_vec_env import BatchVecEnv
from env.factory import build_vec_env
from network.policy import ATB_POLICY_KWARGS
from training.algos import get_algo
from training.config import EnvConfig, PpoConfig, TuneConfig
from training.evaluation import model_policy, run_episodes
from training.schedules import linear_schedule
from training.smdp import SmdpDiscountCallback, smdp_buffer_class

torch.distributions.Distribution.set_default_validate_args(False)

console = Console()
app = typer.Typer()

_RL_ROOT = Path(__file__).resolve().parent.parent.parent  # rl/


# ---------------------------------------------------------------------------
# Optuna sampling
# ---------------------------------------------------------------------------

def _sample_ppo(trial: optuna.Trial, cfg: TuneConfig) -> dict[str, Any]:
    # gamma is NOT searched: train.py hard-asserts ppo.gamma == the RON's
    # option_gamma (one per-tick discount at two hierarchy levels), so a tuned
    # gamma would be unusable without changing the world config.
    return {
        "learning_rate": trial.suggest_float("learning_rate", cfg.lr_min, cfg.lr_max, log=True),
        "clip_range": trial.suggest_float("clip_range", cfg.clip_range_min, cfg.clip_range_max),
        "ent_coef": trial.suggest_float("ent_coef", cfg.ent_coef_min, cfg.ent_coef_max),
        "gae_lambda": trial.suggest_float("gae_lambda", cfg.gae_lambda_min, cfg.gae_lambda_max),
        "batch_size": trial.suggest_categorical("batch_size", cfg.batch_size_opts),
        "n_epochs": trial.suggest_categorical("n_epochs", cfg.n_epochs_opts),
    }


# ---------------------------------------------------------------------------
# Pruning callback
# ---------------------------------------------------------------------------

class _PruneCallback(BaseCallback):
    """Report intermediate game score to Optuna and honour pruning signals."""

    def __init__(self, trial: optuna.Trial, report_every: int = 50_000) -> None:
        super().__init__(verbose=0)
        self.trial = trial
        self.report_every = report_every
        self._last_report = 0
        self._recent: list[float] = []

    def _on_step(self) -> bool:
        dones = self.locals.get("dones")
        infos = self.locals.get("infos", ())
        iter_infos = (
            (infos[i] for i in np.flatnonzero(dones)) if dones is not None else infos
        )
        for info in iter_infos:
            if "episode" in info:
                # Track game score (the same objective evaluated at trial end).
                self._recent.append(float(info.get("score", info["episode"]["r"])))

        if self.num_timesteps - self._last_report >= self.report_every and self._recent:
            mean_s = sum(self._recent) / len(self._recent)
            self.trial.report(mean_s, step=self.num_timesteps)
            self._recent.clear()
            self._last_report = self.num_timesteps
            if self.trial.should_prune():
                raise optuna.TrialPruned()
        return True


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------

def _make_objective(
    tune_cfg: TuneConfig,
    env_cfg: EnvConfig,
    algo: str,
    device: str,
    eval_episodes: int = 64,
    eval_seed: int = 1_000_000,
):
    algo_spec = get_algo(algo)
    dev = get_device(device)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    # Single source of truth for γ: the stage RON's reward.option_gamma — the same
    # value train.py asserts ppo.gamma against.
    import atb
    option_gamma = float(atb.PyBatchEnv(1, env_cfg.config_path).reward_weights()[4])
    eval_env = BatchVecEnv(eval_episodes, env_cfg.config_path, seed=eval_seed)

    def objective(trial: optuna.Trial) -> float:
        params = _sample_ppo(trial, tune_cfg)

        ppo_cfg = PpoConfig(
            n_steps=256,  # match configs/ppo/default.yaml so tuned HPs transfer
            batch_size=params["batch_size"],
            n_epochs=params["n_epochs"],
            gamma=option_gamma,
            gae_lambda=params["gae_lambda"],
            learning_rate=params["learning_rate"],
            learning_rate_final=params["learning_rate"],
            clip_range=params["clip_range"],
            clip_range_final=params["clip_range"],
            ent_coef=params["ent_coef"],
            ent_coef_final=params["ent_coef"],
            vf_coef=0.5,
            max_grad_norm=0.5,
            target_kl=0.02,
        )

        vec_env = build_vec_env(env_cfg, gamma=option_gamma)
        rb_cls = smdp_buffer_class(algo)
        rb_kwargs = (
            {"obs_dtype": torch.bfloat16}
            if (rb_cls is not None and dev.type == "cuda")
            else None
        )

        model = algo_spec.constructor(
            policy=algo_spec.policy,
            env=vec_env,
            rollout_buffer_class=rb_cls,
            rollout_buffer_kwargs=rb_kwargs,
            n_steps=ppo_cfg.n_steps,
            batch_size=ppo_cfg.batch_size,
            n_epochs=ppo_cfg.n_epochs,
            gamma=ppo_cfg.gamma,
            gae_lambda=ppo_cfg.gae_lambda,
            learning_rate=linear_schedule(ppo_cfg.learning_rate, ppo_cfg.learning_rate_final),
            clip_range=ppo_cfg.clip_range,
            ent_coef=ppo_cfg.ent_coef,
            vf_coef=ppo_cfg.vf_coef,
            max_grad_norm=ppo_cfg.max_grad_norm,
            target_kl=ppo_cfg.target_kl,
            policy_kwargs=ATB_POLICY_KWARGS,
            verbose=0,
            seed=42,
            device=device,
        )

        try:
            # SmdpDiscountCallback matches training: γ^k cross-option discounting.
            callbacks: list[BaseCallback] = [SmdpDiscountCallback()]
            if tune_cfg.pruning:
                callbacks.append(_PruneCallback(trial))
            model.learn(tune_cfg.n_timesteps, callback=callbacks)

            # Match BatchedEvalCallback: sampled play scored by game score on fixed maps.
            obs_transform = (
                vec_env.normalize_obs
                if isinstance(vec_env, VecNormalize) and vec_env.norm_obs
                else None
            )
            res = run_episodes(
                model_policy(model, deterministic=False, obs_transform=obs_transform),
                env_cfg.config_path,
                eval_episodes,
                eval_seed,
                env=eval_env,
            )
            mean_score = res.mean_score
        except optuna.TrialPruned:
            raise
        except Exception as exc:
            console.print(f"[red]Trial {trial.number} failed: {exc}[/red]")
            return float("-inf")
        finally:
            vec_env.close()

        return mean_score

    return objective, eval_env


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@app.command()
def tune(
        stage: int = typer.Option(1, "--stage"),
        n_trials: int = typer.Option(50, "--n-trials"),
        n_timesteps: int = typer.Option(500_000, "--n-timesteps"),
        n_envs: int = typer.Option(128, "--n-envs"),
        eval_episodes: int = typer.Option(64, "--eval-episodes"),
        eval_seed: int = typer.Option(1_000_000, "--eval-seed"),
        study_name: str = typer.Option("atb_ppo", "--study-name"),
        device: str = typer.Option("auto", "--device"),
        pruning: bool = typer.Option(True, "--pruning/--no-pruning"),
        algo: str = typer.Option("maskable_ppo", "--algo"),
) -> None:
    tune_cfg = TuneConfig(n_trials=n_trials, n_timesteps=n_timesteps, stage=stage, pruning=pruning)

    # Mirror the env normalisation used in training (configs/env/stage1.yaml:
    # normalize_obs=false, normalize_reward=true). Tuning under a different
    # normalisation would produce hyperparameters that do not transfer, because
    # the value scale seen by the policy would differ between tuning and training.
    env_cfg = EnvConfig(
        stage=stage,
        n_envs=n_envs,
        seed=42,
        normalize_obs=False,
        normalize_reward=True,
    )

    stats_dir = _RL_ROOT / "runs" / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    db_path = stats_dir / f"optuna_{study_name}.db"

    console.rule(f"[bold cyan]Optuna Tuning — {study_name} (stage {stage})")
    console.print(f"  algo       : {algo}")
    console.print(f"  trials     : {n_trials}")
    console.print(f"  timesteps  : {n_timesteps:,} per trial")
    console.print(f"  n_envs     : {n_envs}")
    console.print(f"  pruning    : {pruning}")
    console.print(f"  storage    : {db_path}")

    pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=50_000) if pruning else None
    study = optuna.create_study(
        study_name=study_name,
        storage=f"sqlite:///{db_path}",
        direction="maximize",
        sampler=TPESampler(seed=42),  # type: ignore[arg-type]
        pruner=pruner,
        load_if_exists=True,
    )
    objective, eval_env = _make_objective(
        tune_cfg, env_cfg, algo, device, eval_episodes=eval_episodes, eval_seed=eval_seed,
    )
    try:
        study.optimize(objective, n_trials=n_trials, n_jobs=1)
    finally:
        eval_env.close()

    console.rule("[bold green]Best Trial")
    console.print(f"  value  : {study.best_value:.4f}")
    console.print(f"  params : {study.best_params}")


if __name__ == "__main__":
    app()
