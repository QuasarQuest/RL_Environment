#!/usr/bin/env python3
"""Compare policies on identical maps: trained checkpoints vs greedy bot vs random.

Every policy plays one episode on each of --episodes maps seeded --seed + i, so the
comparison is paired: the same map set for everyone, plus a per-map difference
against the greedy baseline.

Usage:
    rl/.venv/bin/python rl/scripts/evaluate.py --stage 1 greedy random runs/run_s1_X/final.zip
    rl/.venv/bin/python rl/scripts/evaluate.py --stage 3 --episodes 512 runs/run_s3_X/eval_best
    make evaluate ARGS="--stage 2 greedy runs/run_s2_X/final.zip"

    rl/.venv/bin/python rl/scripts/evaluate.py --world assets/world/config_regrowth.ron greedy greedy:4

Policy arguments: `greedy`, `greedy:R` (sustainable bot leaving R gold per region),
`random`, or a model path (.zip, a directory containing best_model.zip, or the path
without .zip). Models play with sampled actions unless --deterministic is given.
--world evaluates on any world .ron instead of a curriculum stage.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch

from env.batch_vec_env import BatchVecEnv
from training.algos import load_model
from training.config import resolve_config_path
from training.evaluation import EvalResult, greedy_policy, model_policy, random_policy, run_episodes

torch.distributions.Distribution.set_default_validate_args(False)


def resolve_model(arg: str) -> Path:
    p = Path(arg)
    for cand in (p, p.with_suffix(".zip"), p / "best_model.zip"):
        if cand.is_file():
            return cand
    raise SystemExit(f"no model found for {arg!r}")


def load_policy(arg: str, deterministic: bool, device: str):
    if arg == "greedy":
        return "greedy", greedy_policy()
    if arg.startswith("greedy:"):
        reserve = int(arg.split(":", 1)[1])
        return arg, greedy_policy(reserve=reserve)
    if arg == "random":
        return "random", random_policy()
    from stable_baselines3.common.vec_env import VecNormalize

    path = resolve_model(arg)
    model = load_model(str(path), device=device)
    transform = None
    candidates = (Path(str(path.with_suffix("")) + "_vecnorm.pkl"), Path(str(path.parent) + "_vecnorm.pkl"))
    for vn in candidates:
        if vn.exists():
            with vn.open("rb") as fh:
                stats: VecNormalize = pickle.load(fh)
            if stats.norm_obs:
                transform = stats.normalize_obs
            break
    label = f"{path.parent.name}/{path.stem}" + (" (argmax)" if deterministic else "")
    return label, model_policy(model, deterministic=deterministic, obs_transform=transform)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", nargs="+", help="greedy | random | model path")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--stage", type=int)
    where.add_argument("--world", help="world .ron path (e.g. assets/world/config_regrowth.ron)")
    ap.add_argument("--episodes", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1_000_000, help="map seed base (matches train.eval_seed)")
    ap.add_argument("--deterministic", action="store_true", help="argmax actions for models")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = args.world if args.world else resolve_config_path(args.stage)
    eval_env = BatchVecEnv(args.episodes, cfg, seed=args.seed)
    try:
        greedy = run_episodes(greedy_policy(), cfg, args.episodes, args.seed, env=eval_env)
        results: list[tuple[str, EvalResult]] = []
        for arg in args.policies:
            label, policy = load_policy(arg, args.deterministic, args.device)
            result = (
                greedy
                if arg == "greedy"
                else run_episodes(policy, cfg, args.episodes, args.seed, env=eval_env)
            )
            results.append((label, result))
    finally:
        eval_env.close()

    last_seed = args.seed + args.episodes - 1
    where_label = f"world {args.world}" if args.world else f"stage {args.stage}"
    print(f"{where_label} | {args.episodes} maps, seeds {args.seed}..{last_seed}\n")
    print(f"{'policy':<36} {'score':>7} {'95% CI':>14} {'Δ vs greedy [95% CI]':>22} "
          f"{'beats greedy':>13} {'decisions':>10} {'collapsed':>9} {'gold left':>9}")
    for label, r in results:
        lo, hi = r.score_ci95()
        diff = r.scores - greedy.scores
        rng = np.random.default_rng(0)
        boot = diff[rng.integers(0, len(diff), (2000, len(diff)))].mean(axis=1)
        d_lo, d_hi = np.percentile(boot, [2.5, 97.5])
        delta = "—" if label == "greedy" else f"{diff.mean():+.2f} [{d_lo:+.1f},{d_hi:+.1f}]"
        wins = "—" if label == "greedy" else f"{100 * (diff > 0).mean():.0f}% maps"
        ci = f"[{lo:.1f}, {hi:.1f}]"
        print(f"{label:<36} {r.mean_score:7.2f} {ci:>14} {delta:>22} {wins:>13} {r.lengths.mean():10.1f} "
              f"{r.collapsed.mean():9.2f} {r.stock.mean():9.1f}")


if __name__ == "__main__":
    main()
