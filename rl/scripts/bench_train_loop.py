#!/usr/bin/env python3
"""Training-loop throughput benchmark with a per-phase time breakdown.

Builds the model exactly like training/train.py (same env factory, SMDP buffer,
policy kwargs, per-step callbacks) but without Hydra, checkpoints, eval or plots,
then times each phase of the PPO iteration:

  rollout: policy forward, env step (Rust sim / Python wrapper), action masks,
           truncation bootstraps, callbacks, buffer add
  update : GAE, PPO train()

Every timer synchronises CUDA at its boundaries, so GPU work is charged to the
phase that queued it. That costs a little throughput; the uninstrumented FPS is
reported separately (--no-breakdown).

Usage:
    rl/.venv/bin/python rl/scripts/bench_train_loop.py
    rl/.venv/bin/python rl/scripts/bench_train_loop.py --stage 3 --n-envs 512 --iters 6
"""
from __future__ import annotations

import argparse
import contextlib
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch
from omegaconf import OmegaConf

from env.factory import build_vec_env
from network.policy import ATB_POLICY_KWARGS
from training.algos import get_algo
from training.callbacks import EntropyCoefScheduleCallback, EpisodeStatsCallback, PolicyTelemetryCallback
from training.config import EnvConfig, PpoConfig
from training.schedules import linear_schedule
from training.smdp import SmdpDiscountCallback, smdp_buffer_class

torch.distributions.Distribution.set_default_validate_args(False)

RL_ROOT = Path(__file__).resolve().parent.parent
T: dict[str, float] = defaultdict(float)
N: dict[str, int] = defaultdict(int)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(name: str, fn):
    def wrapper(*args, **kwargs):
        _sync()
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        _sync()
        T[name] += time.perf_counter() - t0
        N[name] += 1
        return out
    return wrapper


def power_state() -> str:
    parts = []
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        parts.append("profile=" + subprocess.check_output(["powerprofilesctl", "get"], text=True).strip())
    for ps in Path("/sys/class/power_supply").glob("A*"):
        online = ps / "online"
        if online.exists():
            parts.append(f"{ps.name}={'on' if online.read_text().strip() == '1' else 'off'}")
    return " ".join(parts) or "unknown"


def build(stage: int, n_envs: int, ppo_name: str, seed: int, overrides: dict):
    ppo_raw = OmegaConf.to_container(OmegaConf.load(RL_ROOT / "configs" / "ppo" / f"{ppo_name}.yaml"))
    ppo_raw.update(overrides)  # type: ignore[union-attr]
    p = PpoConfig(**ppo_raw)  # type: ignore[arg-type]
    env_raw = OmegaConf.to_container(OmegaConf.load(RL_ROOT / "configs" / "env" / f"stage{stage}.yaml"))
    env_raw.update(n_envs=n_envs, seed=seed)  # type: ignore[union-attr]
    e = EnvConfig(**env_raw)  # type: ignore[arg-type]

    vec_env = build_vec_env(e, gamma=p.gamma)
    algo = get_algo("maskable_ppo")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    model = algo.constructor(
        policy=algo.policy, env=vec_env,
        rollout_buffer_class=smdp_buffer_class("maskable_ppo"),
        rollout_buffer_kwargs={"obs_dtype": torch.bfloat16},
        learning_rate=linear_schedule(p.learning_rate, p.learning_rate_final),
        n_steps=p.n_steps, batch_size=p.batch_size, n_epochs=p.n_epochs,
        gamma=p.gamma, gae_lambda=p.gae_lambda,
        clip_range=linear_schedule(p.clip_range, p.clip_range_final),
        ent_coef=p.ent_coef, vf_coef=p.vf_coef, max_grad_norm=p.max_grad_norm,
        target_kl=p.target_kl,
        policy_kwargs={**ATB_POLICY_KWARGS,
                       "net_arch": {"pi": list(p.net_arch_pi), "vf": list(p.net_arch_vf)}},
        verbose=0, seed=seed, device="cuda",
    )
    return model, vec_env, p


def instrument(model, vec_env) -> None:
    import training.smdp as smdp_mod

    pol = model.policy
    pol.forward = timed("rollout/policy_forward", pol.forward)
    pol.predict_values = timed("rollout/predict_values", pol.predict_values)
    if hasattr(model, "_forward_with_values"):
        model._forward_with_values = timed(
            "rollout/policy_forward (+fused bootstraps)", model._forward_with_values)
    # Module globals SmdpMaskablePPO.collect_rollouts resolves at call time.
    for name, label in (("get_action_masks", "rollout/get_action_masks"),
                        ("obs_as_tensor", "rollout/obs_to_gpu")):
        setattr(smdp_mod, name, timed(label, getattr(smdp_mod, name)))

    # Outermost env step (VecNormalize if present) and the raw Rust call inside it.
    vec_env.step = timed("rollout/env_step_total", vec_env.step)
    inner = vec_env
    while hasattr(inner, "venv"):
        inner = inner.venv
    inner._batch = _TimedBatch(inner._batch)

    buf = model.rollout_buffer
    buf.add = timed("rollout/buffer_add", buf.add)
    buf.compute_returns_and_advantage = timed("update/gae", buf.compute_returns_and_advantage)
    model.train = timed("update/ppo_train", model.train)
    model.collect_rollouts = timed("rollout/TOTAL", model.collect_rollouts)


class _TimedBatch:
    """Proxy over PyBatchEnv that times the Rust step and reset FFI calls."""

    def __init__(self, inner):
        self._inner = inner

    def step_batch_into(self, *args):
        t0 = time.perf_counter()
        out = self._inner.step_batch_into(*args)
        T["rollout/  of which rust step_batch_into"] += time.perf_counter() - t0
        return out

    def reset_flagged_into(self, *args):
        t0 = time.perf_counter()
        out = self._inner.reset_flagged_into(*args)
        T["rollout/  of which rust reset_flagged_into"] += time.perf_counter() - t0
        return out

    def __getattr__(self, name):
        return getattr(self._inner, name)


def run(args, breakdown: bool) -> tuple[float, float]:
    T.clear()
    N.clear()
    model, vec_env, p = build(args.stage, args.n_envs, args.ppo, args.seed, args.override)
    if breakdown:
        instrument(model, vec_env)
    with tempfile.TemporaryDirectory() as tmp:
        callbacks = [
            EpisodeStatsCallback(stats_path=Path(tmp) / "stats.h5"),
            PolicyTelemetryCallback(),
            SmdpDiscountCallback(),
            EntropyCoefScheduleCallback(schedule=linear_schedule(p.ent_coef, p.ent_coef_final)),
        ]
        if breakdown:
            for cb in callbacks:
                cb.on_step = timed(f"rollout/callback {type(cb).__name__}", cb.on_step)
        per_iter = p.n_steps * args.n_envs
        # Warm-up iteration (cudnn autotune, allocator growth) is excluded from timing.
        model.learn(total_timesteps=per_iter, callback=callbacks)
        T.clear()
        N.clear()
        _sync()
        t0 = time.perf_counter()
        model.learn(total_timesteps=per_iter * args.iters, callback=callbacks, reset_num_timesteps=False)
        _sync()
        elapsed = time.perf_counter() - t0
        callbacks[0].close()
    steps = per_iter * args.iters
    vec_env.close()
    del model
    torch.cuda.empty_cache()
    return steps / elapsed, elapsed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--n-envs", type=int, default=128)
    ap.add_argument("--ppo", default="default")
    ap.add_argument("--iters", type=int, default=5, help="timed PPO iterations (after 1 warm-up)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-breakdown", action="store_true")
    ap.add_argument("--set", action="append", default=[], help="ppo override key=value (repeatable)")
    args = ap.parse_args()
    args.override = {k: type_guess(v) for k, v in (s.split("=", 1) for s in args.set)}

    print(f"power: {power_state()} | torch {torch.__version__} | {torch.cuda.get_device_name(0)}")
    print(f"stage={args.stage} n_envs={args.n_envs} ppo={args.ppo} "
          f"overrides={args.override} iters={args.iters}")

    fps, el = run(args, breakdown=False)
    print(f"\nuninstrumented: {fps:,.0f} decisions/s  ({el:.1f}s)")
    if args.no_breakdown:
        return
    fps_i, el_i = run(args, breakdown=True)
    print(f"instrumented  : {fps_i:,.0f} decisions/s  ({el_i:.1f}s)\n")
    for name in sorted(T, key=lambda k: (k.split("/")[0], -T[k])):
        calls = f"{N[name]:>7} calls" if N.get(name) else " " * 13
        print(f"  {name:<52} {T[name]:7.2f}s  {100 * T[name] / el_i:5.1f}%  {calls}")


def type_guess(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
