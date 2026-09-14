"""Semi-MDP (option) discounting for PPO / MaskablePPO.

The env runs temporally-extended options (SimCore::step_option): one agent step is
one high-level decision spanning k sim ticks. The option's OWN reward is already the
intra-option discounted sum Σ γ^i r_i (computed in Rust). What standard PPO/GAE gets
wrong is the CROSS-option bootstrap — it discounts the next state's value by a fixed
γ per decision, regardless of how long the option took. The correct semi-MDP rule is
γ^k for an option of length k, so a long trek to far gold is properly devalued
relative to a short hop to near gold (and a far detour only wins when its payoff
justifies the γ^k discount).

This module provides:
  - a RolloutBuffer that applies γ^(option_ticks) in GAE,
  - SmdpMaskablePPO (the registered `maskable_ppo`): stock MaskablePPO training with
    a rollout loop that records option lengths and bootstraps timeouts with γ^k
    itself, batched into the policy forward pass, and
  - a callback that does the option-length/γ^k bookkeeping for stock algorithms
    (plain PPO, or MaskablePPO used directly); it no-ops under SmdpMaskablePPO.

Wire them in train.py:
    rb_cls = smdp_buffer_class(algo)                  # None for unsupported algos
    model  = Algo(..., rollout_buffer_class=rb_cls)
    callbacks += [SmdpDiscountCallback()]

Algos without an SMDP buffer fall back to plain γ: smdp_buffer_class returns None
and the callback no-ops (the buffer has no `option_ticks`).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch as th
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback

if TYPE_CHECKING:
    from env.batch_vec_env import BatchVecEnv

from gymnasium import spaces
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from sb3_contrib.common.maskable.utils import get_action_masks, is_masking_supported
from stable_baselines3.common.utils import obs_as_tensor

from training.gpu_buffer import GpuMaskableSampleMixin, GpuPpoSampleMixin

# At runtime the mixin is combined with a concrete RolloutBuffer subclass (see
# SmdpRolloutBuffer / SmdpMaskableRolloutBuffer), inheriting gamma, gae_lambda,
# buffer_size, n_envs, values, rewards, advantages, returns, … from it. Declaring
# RolloutBuffer as the static base (type-checking only) lets the checker resolve
# those without changing the runtime MRO — the real base comes from the subclass.
if TYPE_CHECKING:
    _BufBase = RolloutBuffer
else:
    _BufBase = object


class _SmdpGaeMixin(_BufBase):
    """Override GAE to discount each transition by γ^(option_ticks) instead of γ.

    Mirrors stable_baselines3.common.buffers.RolloutBuffer.compute_returns_and_advantage
    exactly, with the single change that the scalar ``self.gamma`` is replaced by a
    per-env ``self.gamma ** self.option_ticks[step]``.
    """

    #: Per-(step, env) option length k; γ^k replaces the scalar γ in GAE. Populated
    #: in reset() and overwritten each step by SmdpDiscountCallback.
    option_ticks: np.ndarray

    def reset(self) -> None:
        super().reset()
        # Default 1 → γ^1 = γ (plain PPO) until the callback writes real option lengths.
        self.option_ticks = np.ones((self.buffer_size, self.n_envs), dtype=np.float32)

    def compute_returns_and_advantage(self, last_values, dones) -> None:
        last_values = last_values.clone().cpu().numpy().flatten()
        last_gae_lam = 0.0
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - dones.astype(np.float32)
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.episode_starts[step + 1]
                next_values = self.values[step + 1]
            disc = self.gamma ** self.option_ticks[step]  # γ^k, per env
            delta = (self.rewards[step]
                     + disc * next_values * next_non_terminal
                     - self.values[step])
            last_gae_lam = delta + disc * self.gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam
        self.returns = self.advantages + self.values


class SmdpRolloutBuffer(_SmdpGaeMixin, GpuPpoSampleMixin, RolloutBuffer):
    """SMDP-discounted rollout buffer for plain PPO, with GPU-resident minibatch
    sampling (see training.gpu_buffer)."""


class SmdpMaskableRolloutBuffer(_SmdpGaeMixin, GpuMaskableSampleMixin, MaskableRolloutBuffer):
    """SMDP-discounted rollout buffer for MaskablePPO, with GPU-resident minibatch
    sampling (see training.gpu_buffer)."""


def smdp_buffer_class(algo: str):
    """Return the SMDP buffer class for `algo`, or None if unsupported."""
    if algo == "maskable_ppo":
        return SmdpMaskableRolloutBuffer
    if algo == "ppo":
        return SmdpRolloutBuffer
    return None  # unsupported algo: plain γ


class SmdpDiscountCallback(BaseCallback):
    """Feed per-step option lengths from the env into the SMDP rollout buffer.

    SB3 calls callback.on_step() once per env step, BEFORE rollout_buffer.add, so
    writing ``option_ticks[buffer.pos]`` lands in the slot add() is about to fill —
    aligning the discount with the transition's reward. No-ops if the buffer is not
    an SMDP buffer or the env lacks option_ticks (single-env).

    It also corrects the timeout value bootstrap to γ^k. Every episode here ends as
    a time-limit truncation, and AFTER this callback SB3 adds ``γ¹ · V(terminal_obs)``
    to the boundary reward (on_policy_algorithm / ppo_mask collect_rollouts) — wrong
    for a final option of length k. Pre-subtracting ``(γ − γ^k) · V(terminal_obs)``
    here makes the net bootstrap ``γ^k · V(terminal_obs)``, matching the γ^k GAE.
    """

    def _find_env(self) -> BatchVecEnv | None:
        env = self.training_env
        seen = 0
        while env is not None and not hasattr(env, "option_ticks") and seen < 8:
            env = getattr(env, "venv", None)
            seen += 1
        if env is not None and hasattr(env, "option_ticks"):
            return cast("BatchVecEnv", env)
        return None

    def _on_step(self) -> bool:
        if isinstance(self.model, SmdpMaskablePPO):
            return True  # it records option lengths and bootstraps γ^k itself
        buf: Any = getattr(self.model, "rollout_buffer", None)
        if buf is None or not hasattr(buf, "option_ticks"):
            return True
        env = self._find_env()
        if env is None:
            return True
        ticks = env.option_ticks()
        pos = buf.pos
        if 0 <= pos < buf.buffer_size:
            buf.option_ticks[pos] = ticks

        # γ^k truncation bootstrap (see class docstring). Mutate rewards IN PLACE —
        # SB3 passes the same array to rollout_buffer.add after its own γ¹ add.
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        rewards = self.locals.get("rewards")
        if dones is None or infos is None or rewards is None:
            return True
        gamma = buf.gamma
        for idx in np.flatnonzero(dones):
            info = infos[idx]
            terminal_obs = info.get("terminal_observation")
            if terminal_obs is None or not info.get("TimeLimit.truncated", False):
                continue
            k = float(ticks[idx])
            if k == 1.0:
                continue
            obs_t, _ = self.model.policy.obs_to_tensor(terminal_obs)
            with th.no_grad():
                v = self.model.policy.predict_values(obs_t).item()  # type: ignore[arg-type]
            rewards[idx] -= (gamma - gamma**k) * v
        return True


def _find_option_env(env: Any) -> BatchVecEnv | None:
    """Walk VecEnv wrappers (e.g. VecNormalize) down to the env exposing option_ticks."""
    for _ in range(8):
        if env is None:
            return None
        if hasattr(env, "option_ticks"):
            return cast("BatchVecEnv", env)
        env = getattr(env, "venv", None)
    return None


class SmdpMaskablePPO(MaskablePPO):
    """MaskablePPO with an SMDP-aware, lower-overhead rollout loop. train() is stock.

    Behaviourally equivalent to MaskablePPO + SmdpMaskableRolloutBuffer +
    SmdpDiscountCallback (verified by rl/tests/test_smdp_ppo.py), with three changes
    to how the rollout is collected:

    - Timeout bootstraps are batched and fused. Stock SB3 runs one value forward pass
      per truncated env per step, and SmdpDiscountCallback ran a second one to correct
      γ¹ → γ^k (~19% of wall time at 128 envs). Here the terminal observations of a
      step ride along in the NEXT step's policy forward pass (the parameters do not
      change during a rollout, so V(terminal_obs) is the same value), and
      γ^k · V(terminal_obs) is added to the stored reward before GAE runs.
    - Option lengths are written into the buffer here, so SmdpDiscountCallback
      becomes a no-op for this class.
    - The rollout buffer receives the policy's device-side observation tensor, so
      observations never travel back to host memory (see training.gpu_buffer).
    """

    def collect_rollouts(  # type: ignore[override]
        self,
        env,
        callback: BaseCallback,
        rollout_buffer,
        n_rollout_steps: int,
        use_masking: bool = True,
    ) -> bool:
        assert isinstance(rollout_buffer, MaskableRolloutBuffer), \
            "RolloutBuffer doesn't support action masking"
        assert self._last_obs is not None, "No previous observation was provided"
        self.policy.set_training_mode(False)
        n_steps = 0
        action_masks = None
        rollout_buffer.reset()

        if use_masking and not is_masking_supported(env):
            raise ValueError(
                "Environment does not support action masking. Consider using ActionMasker wrapper"
            )
        option_env = _find_option_env(env)
        smdp_buf = hasattr(rollout_buffer, "option_ticks")

        callback.on_rollout_start()

        # Bootstrap owed from the previous step: (buffer row, env indices, γ^k, terminal obs).
        pending: tuple[int, np.ndarray, np.ndarray, np.ndarray] | None = None

        while n_steps < n_rollout_steps:
            with th.no_grad():
                obs_tensor = obs_as_tensor(self._last_obs, self.device)  # type: ignore[arg-type]
                if use_masking:
                    action_masks = get_action_masks(env)
                extra = obs_as_tensor(pending[3], self.device) if pending is not None else None
                actions, values, log_probs, extra_values = self._forward_with_values(
                    obs_tensor, extra, action_masks,  # type: ignore[arg-type]
                )
            if pending is not None and extra_values is not None:
                _add_bootstrap(rollout_buffer, pending, extra_values)
                pending = None

            actions = actions.cpu().numpy()
            new_obs, rewards, dones, infos = env.step(actions)
            ticks = option_env.option_ticks() if option_env is not None else None

            self.num_timesteps += env.num_envs

            callback.update_locals(locals())
            if not callback.on_step():
                return False

            self._update_info_buffer(infos, dones)
            n_steps += 1

            if isinstance(self.action_space, spaces.Discrete):
                actions = actions.reshape(-1, 1)

            # Timeout bootstrap for every env truncated this step: r += γ^k · V(terminal_obs)
            # (k = that step's option length), resolved by the next forward pass.
            trunc = np.array([
                i for i in np.flatnonzero(dones)
                if infos[i].get("terminal_observation") is not None
                and infos[i].get("TimeLimit.truncated", False)
            ], dtype=np.int64)
            if trunc.size:
                k = ticks[trunc] if ticks is not None else np.ones(trunc.size, dtype=np.float32)
                term = np.stack([infos[i]["terminal_observation"] for i in trunc])
                pending = (rollout_buffer.pos, trunc, (self.gamma ** k).astype(np.float32), term)

            if smdp_buf and ticks is not None:
                rollout_buffer.option_ticks[rollout_buffer.pos] = ticks  # type: ignore[attr-defined]

            rollout_buffer.add(
                obs_tensor,  # device-side; see training.gpu_buffer
                actions,
                rewards,
                self._last_episode_starts,  # type: ignore[arg-type]
                values,
                log_probs,
                action_masks=action_masks,
            )
            self._last_obs = new_obs  # type: ignore[assignment]
            self._last_episode_starts = dones

        with th.no_grad():
            last_obs = cast(th.Tensor, obs_as_tensor(new_obs, self.device))  # type: ignore[arg-type]
            n_last = last_obs.shape[0]
            if pending is not None:
                last_obs = th.cat([last_obs, obs_as_tensor(pending[3], self.device)])  # type: ignore[arg-type]
            all_values = self.policy.predict_values(last_obs)
            values = all_values[:n_last]
        if pending is not None:
            _add_bootstrap(rollout_buffer, pending, all_values[n_last:])

        rollout_buffer.compute_returns_and_advantage(last_values=values, dones=dones)

        callback.on_rollout_end()

        return True

    def _forward_with_values(
        self, obs: th.Tensor, extra: th.Tensor | None, action_masks: np.ndarray | None,
    ) -> tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor | None]:
        """Policy forward on `obs` (as MaskableActorCriticPolicy.forward) that also
        returns V(extra) from the same batched pass. Actions and log-probs are computed
        for the `obs` rows only, so action sampling consumes the RNG exactly as stock."""
        pol = self.policy
        if extra is None or not pol.share_features_extractor:
            actions, values, log_probs = pol(obs, action_masks=action_masks)
            extra_values = pol.predict_values(extra) if extra is not None else None
            return actions, values, log_probs, extra_values
        n = obs.shape[0]
        features = pol.extract_features(th.cat([obs, extra]))
        latent_pi, latent_vf = pol.mlp_extractor(features)
        all_values = pol.value_net(latent_vf)
        distribution = pol._get_action_dist_from_latent(latent_pi[:n])
        if action_masks is not None:
            distribution.apply_masking(action_masks)
        actions = distribution.get_actions(deterministic=False)
        log_prob = distribution.log_prob(actions)
        actions = actions.reshape((-1, *pol.action_space.shape))  # type: ignore[misc]
        return actions, all_values[:n], log_prob, all_values[n:]


def _add_bootstrap(
    rollout_buffer: Any, pending: tuple[int, np.ndarray, np.ndarray, np.ndarray], values: th.Tensor,
) -> None:
    """Add γ^k · V(terminal_obs) to the rewards already stored in buffer row `pos`."""
    pos, env_idx, discounts, _ = pending
    rollout_buffer.rewards[pos, env_idx] += discounts * values.flatten().float().cpu().numpy()
