"""Bit-exact fingerprint of the Rust sim's output stream.

Hashes obs, rewards, dones, action masks, option lengths and decision telemetry for
seeded, masked-random rollouts on every stage config. Used to prove that sim/FFI
performance work changes nothing observable:

    rl/.venv/bin/python rl/tests/sim_fingerprint.py --write rl/tests/sim_fingerprint.json
    rl/.venv/bin/python rl/tests/sim_fingerprint.py --check rl/tests/sim_fingerprint.json

`step_fn` lets the check run against any stepping entry point that returns the
same (obs, rews, dones) triple as PyBatchEnv.step_batch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import atb

from training.config import resolve_config_path

N_ENVS = 16
N_STEPS = 400
SEEDS = (0, 7)


def fingerprint(stage: int, seed: int, api: str = "copy") -> str:
    """`api="copy"`: step_batch/reset_batch (fresh Python objects each call).
    `api="into"`: step_batch_into/reset_flagged_into (caller-owned buffers).
    Both must hash identically."""
    env = atb.PyBatchEnv(N_ENVS, resolve_config_path(stage), seed)
    a_size = atb.PyBatchEnv.action_size()
    h = hashlib.sha256()
    reset_bytes = bytes(env.reset_all())
    h.update(reset_bytes)
    rng = np.random.default_rng(seed)

    obs_buf = np.frombuffer(bytearray(reset_bytes), dtype=np.float32).reshape(N_ENVS, -1).copy()
    rews_buf = np.zeros(N_ENVS, dtype=np.float32)
    dones_buf = np.zeros(N_ENVS, dtype=bool)
    masks_buf = np.asarray(env.action_masks(), dtype=bool).reshape(N_ENVS, a_size).copy()
    scores_buf = np.zeros(N_ENVS, dtype=np.uint32)

    for _ in range(N_STEPS):
        if api == "copy":
            masks = np.asarray(env.action_masks(), dtype=bool).reshape(N_ENVS, a_size)
        else:
            masks = masks_buf
        h.update(masks.tobytes())
        acts = [int(rng.choice(np.flatnonzero(m))) for m in masks]
        if api == "copy":
            obs, rews, dones = env.step_batch(acts)
            h.update(bytes(obs))
            h.update(np.asarray(rews, dtype=np.float32).tobytes())
            h.update(np.asarray(dones, dtype=bool).tobytes())
        else:
            env.step_batch_into(np.asarray(acts, dtype=np.uint32), obs_buf, rews_buf,
                                dones_buf.view(np.uint8), masks_buf.view(np.uint8), scores_buf)
            h.update(obs_buf.tobytes())
            h.update(rews_buf.tobytes())
            h.update(dones_buf.tobytes())
            dones = dones_buf.tolist()
            for i in np.flatnonzero(dones_buf):
                score = env.get_agents(int(i))[0][4]
                assert scores_buf[i] == score, "scores buffer disagrees with get_agents"
        h.update(np.asarray(env.option_ticks(), dtype=np.uint64).tobytes())
        for part in env.decision_telemetry():
            h.update(np.asarray(part).tobytes())
        done_idx = [i for i, d in enumerate(dones) if d]
        if done_idx:
            if api == "copy":
                h.update(bytes(env.reset_batch(done_idx)))
            else:
                env.reset_flagged_into(dones_buf.view(np.uint8), obs_buf, masks_buf.view(np.uint8))
                h.update(obs_buf[done_idx].tobytes())
    return h.hexdigest()


def compute(api: str = "copy") -> dict[str, str]:
    return {f"stage{s}_seed{seed}": fingerprint(s, seed, api) for s in (1, 2, 3) for seed in SEEDS}


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", type=Path)
    g.add_argument("--check", type=Path)
    args = ap.parse_args()
    fps = compute("copy")
    if args.write:
        args.write.write_text(json.dumps(fps, indent=2) + "\n")
        print(f"wrote {len(fps)} fingerprints → {args.write}")
        return
    expected = json.loads(args.check.read_text())
    for api, got in (("copy", fps), ("into", compute("into"))):
        bad = [k for k in expected if got.get(k) != expected[k]]
        if bad:
            raise SystemExit(f"FINGERPRINT MISMATCH ({api} API): {bad}")
    print(f"all {len(expected)} sim fingerprints match (step_batch and step_batch_into)")


if __name__ == "__main__":
    main()
