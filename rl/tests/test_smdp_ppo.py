"""SmdpMaskablePPO + device-side rollout buffer ≡ stock MaskablePPO + SMDP callback.

Collects one rollout with each path from the same seed and compares everything the
PPO update consumes: observations, actions, masks, rewards (incl. γ^k timeout
bootstraps), episode starts, values, log-probs, option lengths, advantages, returns.
Then checks that minibatches from the device-side buffer match the stock buffer's.

    rl/.venv/bin/python rl/tests/test_smdp_ppo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch as th

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback

from env.factory import build_vec_env
from network.policy import ATB_POLICY_KWARGS
from training.config import EnvConfig
from training.smdp import (
    SmdpDiscountCallback,
    SmdpMaskablePPO,
    SmdpMaskableRolloutBuffer,
    _SmdpGaeMixin,
)

th.distributions.Distribution.set_default_validate_args(False)
# TF32 convolutions pick batch-size-dependent kernels with ~1e-4 relative error; the
# batched bootstrap (N envs per forward) vs stock (1 per forward) would differ by that.
th.backends.cudnn.allow_tf32 = False
th.backends.cuda.matmul.allow_tf32 = False

N_ENVS, N_STEPS, SEED = 8, 96, 11
FIELDS = ("actions", "action_masks", "rewards", "episode_starts", "values", "log_probs",
          "option_ticks", "advantages", "returns")


class RefBuffer(_SmdpGaeMixin, MaskableRolloutBuffer):
    """Stock host-side storage and sampling; only the SMDP GAE mixin."""


class Snapshot(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.data: dict[str, np.ndarray] = {}

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        buf = self.model.rollout_buffer
        self.data = {f: np.array(getattr(buf, f), copy=True) for f in FIELDS}
        obs_dev = getattr(buf, "_obs_dev", None)
        if obs_dev is not None:
            self.data["observations"] = obs_dev.detach().cpu().numpy().copy()
        else:
            self.data["observations"] = np.array(buf.observations, copy=True)


def run(algo_cls, buffer_cls, device: str):
    env = build_vec_env(
        EnvConfig(stage=1, n_envs=N_ENVS, seed=SEED, normalize_obs=False, normalize_reward=True), gamma=0.99,
    )
    kwargs = {**ATB_POLICY_KWARGS,
              "features_extractor_kwargs": {"features_dim": 256, "amp": False, "channels_last": False}}
    model = algo_cls(
        "MlpPolicy", env, n_steps=N_STEPS, batch_size=128, n_epochs=1, gamma=0.99, seed=SEED,
        rollout_buffer_class=buffer_cls, policy_kwargs=kwargs, verbose=0, device=device,
    )
    snap = Snapshot()
    model.learn(N_STEPS * N_ENVS, callback=[SmdpDiscountCallback(), snap])
    return model, snap.data


def main() -> None:
    device = "cuda" if th.cuda.is_available() else "cpu"
    _, ref = run(MaskablePPO, RefBuffer, device)
    new_model, new = run(SmdpMaskablePPO, SmdpMaskableRolloutBuffer, device)

    trunc_steps = int((ref["episode_starts"][1:] > 0).sum())
    assert trunc_steps > 0, "rollout contained no episode ends — test would not cover bootstraps"
    for f in ("observations", "actions", "action_masks", "episode_starts", "option_ticks"):
        assert np.array_equal(ref[f], new[f]), f"{f} differ"
    for f in ("values", "log_probs", "rewards", "advantages", "returns"):
        np.testing.assert_allclose(new[f], ref[f], rtol=1e-4, atol=1e-5, err_msg=f)
    print(f"rollout equivalence OK ({trunc_steps} episode boundaries, device={device})")

    # Minibatch gather from the device-side buffer vs stock swap_and_flatten indexing.
    buf = new_model.rollout_buffer
    flat_ref = ref["observations"].swapaxes(0, 1).reshape(N_STEPS * N_ENVS, -1)
    idx = th.randperm(N_STEPS * N_ENVS, device=buf.device)
    got = buf._gather_obs(idx).cpu().numpy()
    assert np.array_equal(got, flat_ref[idx.cpu().numpy()]), "device-side minibatch obs gather differs"
    print("minibatch gather OK")


if __name__ == "__main__":
    main()
