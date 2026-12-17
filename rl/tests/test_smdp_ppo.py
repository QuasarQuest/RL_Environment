"""SmdpMaskablePPO + device-side rollout buffer ≡ stock MaskablePPO + SMDP callback.

Collects one rollout with each path from the same seed and compares everything the
PPO update consumes: observations, actions, masks, rewards (incl. γ^k timeout
bootstraps), episode starts, values, log-probs, option lengths, advantages, returns.
Then checks that minibatches from the device-side buffer match the stock buffer's.

    rl/.venv/bin/python rl/tests/test_smdp_ppo.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch as th

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from env.factory import build_vec_env
from env.vec_normalize import FastVecNormalize
from network.policy import ATB_POLICY_KWARGS
from training.callbacks import CheckpointCallback, EntropyCoefScheduleCallback
from training.config import EnvConfig
from training.schedules import linear_schedule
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
        buf = cast(Any, self.model).rollout_buffer
        self.data = {f: np.array(getattr(buf, f), copy=True) for f in FIELDS}
        obs_dev = getattr(buf, "_obs_dev", None)
        if obs_dev is not None:
            self.data["observations"] = obs_dev.detach().cpu().numpy().copy()
        else:
            self.data["observations"] = np.array(buf.observations, copy=True)


def run(algo_cls, buffer_cls, device: str, n_envs: int = N_ENVS, n_steps: int = N_STEPS):
    env = build_vec_env(
        EnvConfig(stage=1, n_envs=n_envs, seed=SEED, normalize_obs=False, normalize_reward=True), gamma=0.99,
    )
    kwargs = {**ATB_POLICY_KWARGS,
              "features_extractor_kwargs": {"features_dim": 256, "amp": False, "channels_last": False}}
    model = algo_cls(
        "MlpPolicy", env, n_steps=n_steps, batch_size=128, n_epochs=1, gamma=0.99, seed=SEED,
        rollout_buffer_class=buffer_cls, policy_kwargs=kwargs, verbose=0, device=device,
    )
    snap = Snapshot()
    model.learn(n_steps * n_envs, callback=[SmdpDiscountCallback(), snap])
    return model, snap.data


def test_smdp_rollout_and_train_equivalence() -> None:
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

    # Post-update policy weights match stock MaskablePPO.train() exactly on CPU
    # (avoids CUDA conv-backward / fused-Adam rounding sign-flips near zero grads).
    ref_cpu, _ = run(MaskablePPO, RefBuffer, "cpu", n_envs=4, n_steps=32)
    new_cpu, _ = run(SmdpMaskablePPO, SmdpMaskableRolloutBuffer, "cpu", n_envs=4, n_steps=32)
    for (name, p_ref), (_, p_new) in zip(
        ref_cpu.policy.named_parameters(), new_cpu.policy.named_parameters(), strict=True
    ):
        np.testing.assert_allclose(
            p_new.detach().numpy(),
            p_ref.detach().numpy(),
            rtol=1e-4,
            atol=1e-5,
            err_msg=f"post-train param mismatch: {name}",
        )
    print("train() equivalence OK")

    # Minibatch gather from the device-side buffer vs stock swap_and_flatten indexing.
    buf = cast(Any, new_model.rollout_buffer)
    flat_ref = ref["observations"].swapaxes(0, 1).reshape(N_STEPS * N_ENVS, -1)
    idx = th.randperm(N_STEPS * N_ENVS, device=buf.device)
    got = buf._gather_obs(idx).cpu().numpy()
    assert np.array_equal(got, flat_ref[idx.cpu().numpy()]), "device-side minibatch obs gather differs"
    print("minibatch gather OK")


def test_fast_vecnorm_zero_copy_and_resume_schedules() -> None:
    device = "cuda" if th.cuda.is_available() else "cpu"
    env = build_vec_env(
        EnvConfig(stage=1, n_envs=4, seed=SEED, normalize_obs=False, normalize_reward=True), gamma=0.99,
    )
    assert isinstance(env, FastVecNormalize)
    obs = env.reset()
    # norm_obs=False must return the exact underlying buffer without deepcopying.
    assert obs is env.old_obs

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        model = SmdpMaskablePPO(
            "MlpPolicy", env, n_steps=32, batch_size=64, n_epochs=1, gamma=0.99, seed=SEED,
            rollout_buffer_class=SmdpMaskableRolloutBuffer,
            policy_kwargs=ATB_POLICY_KWARGS, verbose=0, device=device,
        )
        model.learn(128)
        save_path = tmp_path / "ckpt"
        model.save(str(save_path))
        vn_path = tmp_path / "ckpt_vecnorm.pkl"
        env.save(str(vn_path))

        # CUDA-trained checkpoint must load cleanly on CPU (fused Adam stripped).
        cpu_model = SmdpMaskablePPO.load(str(save_path), device="cpu")
        assert cpu_model.device.type == "cpu"

        # VecNormalize round-trip works with FastVecNormalize pickles.
        loaded_vn = VecNormalize.load(str(vn_path), env.venv)
        assert np.allclose(loaded_vn.ret_rms.var, env.ret_rms.var)

        # Resumed run: schedules start at 1.0 over THIS budget and CheckpointCallback
        # does not fire on step 1.
        seen_ent: list[float] = []
        ent_cb = EntropyCoefScheduleCallback(
            schedule=lambda p: (seen_ent.append(p), linear_schedule(0.1, 0.01)(p))[1]
        )
        ckpt_cb = CheckpointCallback(save_freq=64, ckpt_dir=tmp_path / "resumed_ckpts", verbose=0)
        resumed = SmdpMaskablePPO.load(str(save_path), env=env, device=device)
        resumed.learn(128, callback=[ent_cb, ckpt_cb], reset_num_timesteps=False)
        assert seen_ent and np.isclose(seen_ent[0], 1.0), f"expected resume progress=1.0, got {seen_ent}"
        # First save should occur at +64 steps (step 192), not on step 1 (step 132).
        saved = sorted(p.name for p in (tmp_path / "resumed_ckpts").glob("step_*.zip"))
        assert "step_132.zip" not in saved, f"checkpoint fired on step 1 of resume: {saved}"
    env.close()
    print("FastVecNormalize + resume schedules + CPU reload OK")


def main() -> None:
    test_smdp_rollout_and_train_equivalence()
    test_fast_vecnorm_zero_copy_and_resume_schedules()


if __name__ == "__main__":
    main()
