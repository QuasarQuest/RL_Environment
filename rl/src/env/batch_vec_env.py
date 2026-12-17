"""SB3-compatible VecEnv backed by the Rayon-parallel Rust BatchEnv.

Observation protocol
--------------------
Zero-copy: the env owns preallocated numpy buffers (obs, rewards, dones, masks,
scores) and Rust writes straight into them via step_batch_into/reset_flagged_into,
with the GIL released during the Rayon step. Observations are flat
(n_envs, OBS_TOTAL) = (n_envs, 8692); AtbCnnExtractor splits crop + minimap +
cluster features internally.

Two observation buffers alternate between steps, so the array returned by one step
stays intact while the next step writes. SB3's stock rollout loop holds the previous
step's obs (`_last_obs`) across the following env.step, so a single reused buffer
would silently corrupt it. On CUDA machines the buffers are page-locked (pinned),
which lets the policy's host→GPU upload skip a staging copy.

Score tracking
--------------
True episode score read from Rust via get_agents() on episode end.
One FFI call per done env per episode — negligible overhead.

Truncation vs termination
-------------------------
Rust ends an episode ONLY when the match timer expires (match_duration_ticks);
the agent respawns on death rather than terminating. Every `done` is therefore a
time-limit truncation, not a true MDP terminal. We surface this to SB3 via
`infos[i]["TimeLimit.truncated"] = True`, which is the flag SB3's PPO checks
before bootstrapping V(terminal_observation). Without it, the value target at
every episode boundary is wrongly treated as 0, biasing value estimates low.
(If a true terminal condition is ever added to the sim, expose a
per-env `truncated` flag from Rust and set this from that instead of `True`.)

Profiling
---------
Set ATB_PROFILE_STEPS=1 in env to print sim/total wall-time ratio every
100 step_wait calls. Lets you see whether throughput is sim-bound or
PPO-update bound without a full profiler run.
"""
from __future__ import annotations

import os
import time
from typing import Any, cast

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecEnv

from network.extractor import ACTION_SIZE
from network.extractor import OBS_TOTAL as _OBS_TOTAL

_OBS_DTYPE = np.float32
_OBS_FLAT_SHAPE = (_OBS_TOTAL,)

# Profiling: print sim/total ratio every N step_wait calls when enabled.
_PROFILE_ENABLED = os.environ.get("ATB_PROFILE_STEPS", "0") == "1"
_PROFILE_INTERVAL = 100


def _assert_rust_python_contract(atb_module: Any) -> None:
    """Fail loudly if the compiled Rust extension and the Python observation
    layout disagree. Cheap insurance against a stale `maturin develop` build
    after changing OBS_CHANNELS / minimap / cluster constants on either side —
    a mismatch would otherwise silently misalign every env's observation.
    """
    rust_total = atb_module.PyBatchEnv.obs_total()
    if rust_total != _OBS_TOTAL:
        raise RuntimeError(
            f"Observation size mismatch: Rust exposes OBS_TOTAL={rust_total} but "
            f"network.extractor expects {_OBS_TOTAL}. Rebuild the atb extension "
            f"(`maturin develop`) after changing the Rust observation layout."
        )
    rust_actions = atb_module.PyBatchEnv.action_size()
    if rust_actions != ACTION_SIZE:
        raise RuntimeError(
            f"Action size mismatch: Rust exposes ACTION_SIZE={rust_actions} but "
            f"network.extractor expects {ACTION_SIZE}. Rebuild the atb extension."
        )


class BatchVecEnv(VecEnv):
    """Rayon-parallel vectorised env. Drop-in for SubprocVecEnv."""

    def __init__(
            self,
            n_envs: int,
            config_path: str,
            stage: int = 1,
            seed: int | None = None,
    ) -> None:
        import atb

        _assert_rust_python_contract(atb)

        # Rust seeds env i with seed + i (reproducible batch); None → OS entropy.
        self._batch: Any = atb.PyBatchEnv(n_envs, config_path, seed)
        self._config_path = config_path
        self._seed = seed
        self._stage = stage

        # Flat 1D observation space — AtbCnnExtractor splits crop + minimap + cluster features.
        obs_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=_OBS_FLAT_SHAPE, dtype=_OBS_DTYPE
        )
        act_space = spaces.Discrete(ACTION_SIZE)

        super().__init__(n_envs, obs_space, act_space)

        self._ep_rewards = np.zeros(n_envs, dtype=np.float32)
        self._ep_lengths = np.zeros(n_envs, dtype=np.int32)

        # Rust writes into these (see module docstring).
        self._obs_bufs = [self._host_buffer((n_envs, _OBS_TOTAL)) for _ in range(2)]
        self._obs_flip = 0
        self._rews = np.zeros(n_envs, dtype=np.float32)
        self._dones = np.zeros(n_envs, dtype=bool)
        self._masks = np.zeros((n_envs, ACTION_SIZE), dtype=bool)
        self._scores = np.zeros(n_envs, dtype=np.uint32)
        self._collapsed = np.zeros(n_envs, dtype=np.uint32)
        self._stock = np.zeros(n_envs, dtype=np.uint32)

        self._pending_actions: np.ndarray | None = None

        # ── Profiling state ──────────────────────────────────────────────────
        # _t_sim   : cumulative wall-time spent in Rust step_batch FFI call.
        # _t_total : cumulative wall-time spent in step_wait (sim + Python post).
        # _n_steps : step_wait calls since last report.
        self._t_sim: float = 0.0
        self._t_total: float = 0.0
        self._n_steps: int = 0

    # ── Helpers ────────────────────────────────────────────────────────────────

    @property
    def batch(self) -> Any:
        """The underlying Rust ``PyBatchEnv``.

        Exposed for offline tooling (e.g. the trace recorder) that needs direct
        per-env introspection — get_agents / get_items / get_trace / get_tiles /
        reward_weights — which the SB3 VecEnv API doesn't surface. Training code
        should prefer the public VecEnv methods above.
        """
        return self._batch

    @staticmethod
    def _host_buffer(shape: tuple[int, ...]) -> np.ndarray:
        """float32 host array; page-locked when CUDA is available (faster H2D upload)."""
        if torch.cuda.is_available():
            return torch.zeros(shape, dtype=torch.float32, pin_memory=True).numpy()
        return np.zeros(shape, dtype=_OBS_DTYPE)

    def _sync_masks(self) -> None:
        """Copy the Rust batch's current masks into the mask buffer (after reset/reseed)."""
        flat = np.asarray(self._batch.action_masks(), dtype=bool)
        self._masks[:] = flat.reshape(self.num_envs, ACTION_SIZE)

    def _action_masks_all(self) -> np.ndarray:
        """Per-env action masks as a (n_envs, ACTION_SIZE) bool array.

        Reflects the state after the most recent step / reset (Rust writes the mask
        buffer in the same call). MaskablePPO reaches this via env_method below.
        """
        return self._masks

    # ── VecEnv ─────────────────────────────────────────────────────────────────

    def reset(self) -> np.ndarray:
        obs = self._obs_bufs[self._obs_flip]
        obs[:] = np.frombuffer(self._batch.reset_all(), dtype=_OBS_DTYPE).reshape(self.num_envs, _OBS_TOTAL)
        self._sync_masks()
        self._ep_rewards[:] = 0.0
        self._ep_lengths[:] = 0
        return obs

    def step_async(self, actions: np.ndarray) -> None:
        self._pending_actions = actions

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        assert self._pending_actions is not None, "step_async must be called first"

        t_wait_start = time.perf_counter() if _PROFILE_ENABLED else 0.0

        # Alternate obs buffers so the previous step's returned array stays valid.
        self._obs_flip ^= 1
        obs = self._obs_bufs[self._obs_flip]
        actions = np.ascontiguousarray(self._pending_actions, dtype=np.uint32).reshape(self.num_envs)

        t_sim_start = time.perf_counter() if _PROFILE_ENABLED else 0.0
        self._batch.step_batch_into(actions, obs, self._rews, self._dones.view(np.uint8),
                                    self._masks.view(np.uint8), self._scores)
        if _PROFILE_ENABLED:
            self._t_sim += time.perf_counter() - t_sim_start

        self._pending_actions = None

        # Copies: SB3 keeps `dones` across steps (as episode starts) and VecNormalize
        # keeps raw rewards; both buffers are overwritten by the next step.
        rews = self._rews.copy()
        dones = self._dones.copy()

        self._ep_rewards += rews
        self._ep_lengths += 1

        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        done_idx = np.flatnonzero(dones)
        if len(done_idx) > 0:
            # Renewable-gold episode stats (all zero collapse counts without regrowth).
            self._batch.regrowth_stats_into(self._collapsed, self._stock)
        for i in done_idx:
            infos[i]["terminal_observation"] = obs[i].copy()
            # Every episode end is a match-timer truncation (see module docstring),
            # so flag it as such — SB3 bootstraps V(terminal_observation) only when
            # this is True; otherwise it treats the boundary as a true terminal.
            infos[i]["TimeLimit.truncated"] = True
            infos[i]["episode"] = {
                "r": float(self._ep_rewards[i]),
                "l": int(self._ep_lengths[i]),
            }
            # True score, written by Rust in the same step call (before the reset below).
            infos[i]["score"] = float(self._scores[i])
            infos[i]["collapsed_regions"] = int(self._collapsed[i])
            infos[i]["gold_stock"] = int(self._stock[i])

            self._ep_rewards[i] = 0.0
            self._ep_lengths[i] = 0

        # One parallel reset for all done envs, writing their fresh obs/masks in place.
        if len(done_idx) > 0:
            self._batch.reset_flagged_into(self._dones.view(np.uint8), obs, self._masks.view(np.uint8))

        result = obs, rews, dones, infos

        if _PROFILE_ENABLED:
            self._t_total += time.perf_counter() - t_wait_start
            self._n_steps += 1
            if self._n_steps >= _PROFILE_INTERVAL:
                sim_ms = (self._t_sim / self._n_steps) * 1000.0
                tot_ms = (self._t_total / self._n_steps) * 1000.0
                ratio = self._t_sim / self._t_total if self._t_total > 0 else 0.0
                py_ms = tot_ms - sim_ms
                # \r overwrites in-place when running standalone; keep \n for log capture.
                print(
                    f"[BatchVecEnv profile] "
                    f"step_wait {tot_ms:6.2f}ms  "
                    f"(sim {sim_ms:6.2f}ms = {ratio * 100:5.1f}%, "
                    f"py-post {py_ms:5.2f}ms)  "
                    f"n_envs={self.num_envs}",
                    flush=True,
                )
                self._t_sim = 0.0
                self._t_total = 0.0
                self._n_steps = 0

        return result

    def close(self) -> None:
        pass

    # ── SB3 extras ─────────────────────────────────────────────────────────────

    def env_is_wrapped(self, wrapper_class: type, indices=None) -> list[bool]:
        indices = self._get_target_indices(indices)
        if wrapper_class is Monitor:
            return [True] * len(indices)
        return [False] * len(indices)

    def get_attr(self, attr_name: str, indices=None) -> list[Any]:
        return [None] * len(self._get_target_indices(indices))

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        pass

    def env_method(
            self,
            method_name: str,
            *method_args: Any,
            indices=None,
            **method_kwargs: Any,
    ) -> list[Any]:
        target = self._get_target_indices(indices)
        # MaskablePPO's get_action_masks(VecEnv) calls env_method("action_masks").
        if method_name == "action_masks":
            masks = self._action_masks_all()
            return [masks[i] for i in target]
        return [None] * len(target)

    def action_masks(self) -> np.ndarray:
        """Direct accessor (n_envs, ACTION_SIZE) — convenience alongside env_method."""
        return self._action_masks_all()

    def decision_telemetry(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Per-env decision telemetry from the most recent step_batch.

        Returns (chosen_gold_dist, is_cluster, own_region_had_gold, skipped_own),
        each shape (n_envs,). chosen_gold_dist is Chebyshev distance to the gold the
        policy committed to (−1 for non-gold actions). Consumed by
        PolicyTelemetryCallback to log chosen-region distance + own-region skip rate.
        """
        dist, is_cluster, own_gold, skipped = self._batch.decision_telemetry()
        return (
            np.asarray(dist, dtype=np.int64),
            np.asarray(is_cluster, dtype=bool),
            np.asarray(own_gold, dtype=bool),
            np.asarray(skipped, dtype=bool),
        )

    def option_ticks(self) -> np.ndarray:
        """Per-env option length (sim ticks) from the most recent step_batch, shape
        (n_envs,). Drives the SMDP γ^k cross-option discount (see SmdpRolloutBuffer)."""
        return np.asarray(self._batch.option_ticks(), dtype=np.float32)

    def seed(self, seed: int | None = None, *, force: bool = False) -> list[int | None]:
        if seed is not None and (force or seed != self._seed):
            # The Rust batch takes its seed at construction — rebuild to reseed
            # while reusing all preallocated host / pinned buffers.
            import atb
            self._batch = atb.PyBatchEnv(self.num_envs, self._config_path, seed)
            self._seed = seed
            self._sync_masks()
        if self._seed is None:
            return [None] * self.num_envs
        return [self._seed + i for i in range(self.num_envs)]

    def render(self, mode: str | None = "human") -> None:
        return None

    def _get_target_indices(self, indices) -> list[int]:
        if indices is None:
            return list(range(self.num_envs))
        if isinstance(indices, int):
            return [indices]
        return list(indices)

    def __repr__(self) -> str:
        return (
            f"BatchVecEnv(n_envs={self.num_envs}, stage={self._stage}, "
            f"obs_flat={_OBS_TOTAL}, act={cast(spaces.Discrete, self.action_space).n})"
        )
