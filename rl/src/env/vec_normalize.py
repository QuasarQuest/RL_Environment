"""Zero-copy, SMDP-aware VecNormalize subclass.

Two improvements over stock ``stable_baselines3.common.vec_env.VecNormalize``:

1. No spurious ``deepcopy(obs)`` when ``norm_obs=False``. Stock ``VecNormalize``
   calls ``deepcopy(obs)`` on every ``step_wait()`` and every ``terminal_observation``
   even when observation normalization is disabled — copying 4.5–18 MB on CPU every
   step AND converting ``BatchVecEnv``'s page-locked (pinned) buffers back into
   ordinary pageable memory. Returning ``obs`` directly keeps H2D transfers zero-copy
   and pinned.
2. SMDP-consistent return tracking. When the wrapped env exposes ``option_ticks()``,
   ``_update_reward`` discounts the running return by ``gamma ** option_ticks``
   instead of scalar ``gamma``, matching the intra-option and GAE discounting.

Pickle format remains compatible with ``VecNormalize.load()`` and ``pickle.load()``.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from stable_baselines3.common.vec_env import VecEnv, VecNormalize


def _unwrap_option_env(env: Any) -> Any | None:
    cur = env
    for _ in range(8):
        if cur is None:
            return None
        if hasattr(cur, "option_ticks"):
            return cur
        cur = getattr(cur, "venv", None)
    return None


class FastVecNormalize(VecNormalize):
    """VecNormalize that skips obs deepcopy when ``norm_obs=False`` and uses γ^k."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._option_env: Any | None = _unwrap_option_env(self.venv)

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state.pop("_option_env", None)
        return state

    def set_venv(self, venv: VecEnv) -> None:
        super().set_venv(venv)
        self._option_env = _unwrap_option_env(venv)

    def normalize_obs(self, obs: np.ndarray | dict[str, np.ndarray]) -> np.ndarray | dict[str, np.ndarray]:
        if not self.norm_obs:
            return obs
        return super().normalize_obs(obs)

    def _update_reward(self, reward: np.ndarray) -> None:
        opt_env = getattr(self, "_option_env", None)
        if opt_env is not None:
            disc = self.gamma ** opt_env.option_ticks().astype(np.float64)
            self.returns = self.returns * disc + reward
        else:
            self.returns = self.returns * self.gamma + reward
        assert self.ret_rms is not None
        self.ret_rms.update(self.returns)

    def step_wait(self):
        assert self.venv is not None
        obs, rewards, dones, infos = self.venv.step_wait()
        assert isinstance(obs, (np.ndarray, dict))
        self.old_obs = obs
        self.old_reward = rewards

        if self.norm_obs:
            if self.training:
                if isinstance(obs, dict) and isinstance(self.obs_rms, dict):
                    for key in self.obs_rms:
                        self.obs_rms[key].update(obs[key])
                else:
                    assert isinstance(obs, np.ndarray)
                    assert self.obs_rms is not None and not isinstance(self.obs_rms, dict)
                    self.obs_rms.update(obs)
            obs = self.normalize_obs(obs)

            for idx in np.flatnonzero(dones):
                if "terminal_observation" in infos[idx]:
                    infos[idx]["terminal_observation"] = self.normalize_obs(
                        infos[idx]["terminal_observation"]
                    )

        if self.training:
            self._update_reward(rewards)
        rewards = self.normalize_reward(rewards)

        self.returns[dones] = 0
        return obs, rewards, dones, infos
