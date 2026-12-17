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
import torch.nn.functional as F
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import explained_variance
from stable_baselines3.common.utils import obs_as_tensor as _sb3_obs_as_tensor

if TYPE_CHECKING:
    from env.batch_vec_env import BatchVecEnv

from gymnasium import spaces
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from sb3_contrib.common.maskable.utils import get_action_masks as _sb3_get_action_masks
from sb3_contrib.common.maskable.utils import is_masking_supported

from training.gpu_buffer import GpuMaskableSampleMixin, GpuPpoSampleMixin


def obs_as_tensor(obs: Any, device: th.device) -> th.Tensor:
    """Move observations to ``device``, using async DMA when pinned host buffers are passed."""
    if isinstance(obs, np.ndarray):
        return th.from_numpy(obs).to(device, non_blocking=device.type == "cuda")
    if isinstance(obs, th.Tensor):
        return obs.to(device, non_blocking=device.type == "cuda")
    return cast(th.Tensor, _sb3_obs_as_tensor(obs, device))


def get_action_masks(env: Any) -> np.ndarray:
    """Fast path for BatchVecEnv: copy contiguous (n_envs, A) masks without list+stack."""
    cur = env
    for _ in range(8):
        if cur is None:
            break
        if hasattr(cur, "_action_masks_all"):
            # Copy (~1.6 KB at 128 envs) because env.step() overwrites BatchVecEnv._masks
            # in place before rollout_buffer.add() stores this step's masks.
            return cur._action_masks_all().copy()
        cur = getattr(cur, "venv", None)
    return _sb3_get_action_masks(env)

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

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._env: BatchVecEnv | None = None
        self._env_resolved = False

    def _find_env(self) -> BatchVecEnv | None:
        env = self.training_env
        seen = 0
        while env is not None and not hasattr(env, "option_ticks") and seen < 8:
            env = getattr(env, "venv", None)
            seen += 1
        if env is not None and hasattr(env, "option_ticks"):
            return cast("BatchVecEnv", env)
        return None

    def _on_training_start(self) -> None:
        self._env = self._find_env()
        self._env_resolved = True

    def _on_step(self) -> bool:
        if isinstance(self.model, SmdpMaskablePPO):
            return True  # it records option lengths and bootstraps γ^k itself
        buf: Any = getattr(self.model, "rollout_buffer", None)
        if buf is None or not hasattr(buf, "option_ticks"):
            return True
        if not self._env_resolved:
            self._env = self._find_env()
            self._env_resolved = True
        env = self._env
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
    """MaskablePPO with an SMDP-aware rollout loop and low-sync PPO updates.

    Behaviourally equivalent to MaskablePPO + SmdpMaskableRolloutBuffer +
    SmdpDiscountCallback (verified by rl/tests/test_smdp_ppo.py), with:

    - Batched, fused timeout bootstraps (γ^k · V(terminal_obs) piggybacked onto the
      next step's policy forward pass).
    - Direct option-length recording and device-resident rollout observations
      (async pinned H2D + optional bfloat16 buffer storage).
    - Low-sync PPO train() loop: fused Adam on CUDA, zero_grad(set_to_none=True),
      and device-side metric accumulation (no per-minibatch .item() stalls).
    - Per-learn-budget progress tracking so curriculum resumes start schedules at 1.0.
    """

    def _setup_model(self) -> None:
        # Enable fused Adam on CUDA (single multi-tensor kernel per step), and strip
        # it when loading a CUDA-saved checkpoint onto CPU (export / trace / CPU eval).
        pk = dict(self.policy_kwargs)
        opt_cls = pk.get("optimizer_class", th.optim.Adam)
        opt_kw = dict(pk.get("optimizer_kwargs") or {})
        if self.device.type == "cuda":
            if opt_cls in (th.optim.Adam, th.optim.AdamW) and "fused" not in opt_kw:
                opt_kw["fused"] = True
        else:
            opt_kw.pop("fused", None)
        if opt_kw:
            pk["optimizer_kwargs"] = opt_kw
        else:
            pk.pop("optimizer_kwargs", None)
        self.policy_kwargs = pk
        super()._setup_model()

    def _update_current_progress_remaining(self, num_timesteps: int, total_timesteps: int) -> None:
        # Decay 1 → 0 over THIS learn() call's budget even when reset_num_timesteps=False
        # (curriculum stage hot-starts / resumes). Identical to stock when start == 0.
        start = getattr(self, "_num_timesteps_at_start", 0)
        budget = total_timesteps - start
        if budget > 0:
            self._current_progress_remaining = max(
                0.0, min(1.0, 1.0 - float(num_timesteps - start) / float(budget))
            )
        else:
            super()._update_current_progress_remaining(num_timesteps, total_timesteps)

    def train(self) -> None:
        """PPO update without per-minibatch host-sync stalls; fused Adam + set_to_none."""
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        clip_range_vf = (
            self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]
            if self.clip_range_vf is not None else None
        )

        # Accumulate metrics on-device and sync once at the end of train().
        zero = th.zeros((), dtype=th.float32, device=self.device)
        pg_sum = zero.clone()
        vf_sum = zero.clone()
        ent_sum = zero.clone()
        cf_sum = zero.clone()
        kl_sum = zero.clone()
        n_mb = 0
        last_loss: th.Tensor | None = None
        continue_training = True
        discrete_actions = isinstance(self.action_space, spaces.Discrete)

        for _epoch in range(self.n_epochs):
            epoch_kl_sum = zero.clone()
            epoch_mb = 0
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if discrete_actions:
                    actions = actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations,
                    actions,
                    action_masks=rollout_data.action_masks,
                )
                values = values.flatten()

                advantages = rollout_data.advantages
                if self.normalize_advantage and advantages.numel() > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                log_ratio = log_prob - rollout_data.old_log_prob
                ratio = th.exp(log_ratio)

                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                if clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                value_loss = F.mse_loss(rollout_data.returns, values_pred)

                entropy_loss = -th.mean(-log_prob) if entropy is None else -th.mean(entropy)

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss

                with th.no_grad():
                    approx_kl_t = th.mean((ratio - 1.0) - log_ratio)
                    clip_frac_t = th.mean((th.abs(ratio - 1.0) > clip_range).float())

                pg_sum = pg_sum + policy_loss.detach()
                vf_sum = vf_sum + value_loss.detach()
                ent_sum = ent_sum + entropy_loss.detach()
                cf_sum = cf_sum + clip_frac_t
                epoch_kl_sum = epoch_kl_sum + approx_kl_t
                epoch_mb += 1
                n_mb += 1
                last_loss = loss.detach()

                if self.target_kl is not None:
                    approx_kl_val = float(approx_kl_t.item())
                    if approx_kl_val > 1.5 * self.target_kl:
                        continue_training = False
                        if self.verbose >= 1:
                            print(
                                f"Early stopping at epoch {_epoch} due to "
                                f"reaching max kl: {approx_kl_val:.2f}"
                            )
                        break

                self.policy.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            kl_sum = epoch_kl_sum
            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(
            self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten()
        )
        inv_n = 1.0 / max(n_mb, 1)
        inv_epoch = 1.0 / max(epoch_mb, 1)
        # Single host sync for all scalar logs.
        stats = th.stack([
            ent_sum * inv_n,
            pg_sum * inv_n,
            vf_sum * inv_n,
            kl_sum * inv_epoch,
            cf_sum * inv_n,
            last_loss if last_loss is not None else zero,
        ]).cpu().tolist()

        self.logger.record("train/entropy_loss", stats[0])
        self.logger.record("train/policy_gradient_loss", stats[1])
        self.logger.record("train/value_loss", stats[2])
        self.logger.record("train/approx_kl", stats[3])
        self.logger.record("train/clip_fraction", stats[4])
        self.logger.record("train/loss", stats[5])
        self.logger.record("train/explained_variance", explained_var)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)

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
        new_obs: Any = self._last_obs
        dones: np.ndarray = cast(np.ndarray, self._last_episode_starts)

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
