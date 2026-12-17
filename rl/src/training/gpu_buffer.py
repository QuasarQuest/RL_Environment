"""Device-resident observations and minibatch sampling for on-policy rollout buffers.

Two costs of SB3's stock RolloutBuffer, both measured on this project's config:

1. Minibatch transfers. get()/_get_samples() calls self.to_torch() once per field per
   minibatch — each its own CPU->GPU transfer (~9,000 torch.tensor() calls, ~17% of
   wall time in an early profile). Since `get()` runs once per PPO epoch and
   generator_ready only guards the swap_and_flatten reshape, stock SB3 re-transfers
   every field every epoch too. Here each scalar field is transferred once per
   rollout and minibatches are indexed on the device.

2. Observation round trips. The policy already moved each step's observations to the
   GPU, yet the stock buffer copies them back into a (n_steps, n_envs, OBS_TOTAL)
   numpy array (1.1 GB at 128 envs, freshly np.zeros'd every rollout), flattens that
   with another host copy, and uploads it again for training. Here observations are
   written straight into a preallocated device tensor (add() accepts the policy's
   tensor as-is; numpy obs still work) and minibatches gather rows from it directly.

Minibatch semantics mirror upstream get()/_get_samples() exactly: same permutation
call, same batch boundaries, same flat index order (env-major, as swap_and_flatten).
"""
from __future__ import annotations

from collections.abc import Generator
from typing import TYPE_CHECKING

import numpy as np
import torch as th
from sb3_contrib.common.maskable.buffers import MaskableRolloutBufferSamples
from stable_baselines3.common.type_aliases import RolloutBufferSamples

if TYPE_CHECKING:
    from stable_baselines3.common.buffers import RolloutBuffer as _BufBase
else:
    _BufBase = object


class _GpuSampleMixin(_BufBase):
    """Shared reset()/add()/get() — subclasses set `_tensor_fields` and `_make_samples`."""

    _tensor_fields: tuple[str, ...]
    _gpu_fields: dict[str, th.Tensor]
    _obs_dev: th.Tensor | None = None
    _obs_dtype: th.dtype = th.float32

    #: Fields stored as (buffer_size, n_envs) — i.e. one scalar per sample.
    #: swap_and_flatten() pads 2D input to a trailing size-1 dim (see its
    #: docstring/impl: `shape = (*shape, 1)` when len(shape) < 3), giving
    #: (buffer_len, 1). Stock _get_samples squeezes that via `.flatten()` per
    #: minibatch; we do it once, on the full array, right after flattening.
    _scalar_fields = ("values", "log_probs", "advantages", "returns")

    def __init__(self, *args, obs_dtype: th.dtype = th.float32, **kwargs) -> None:
        self._obs_dtype = obs_dtype
        super().__init__(*args, **kwargs)

    def reset(self) -> None:
        super().reset()
        # The stock reset np.zeros'd a full-size host observation array; np.zeros maps
        # pages lazily, so dropping it untouched costs nothing. add() writes a
        # zero-width placeholder row instead, keeping the stock bookkeeping intact.
        self.observations = np.empty((self.buffer_size, self.n_envs, 0), dtype=np.float32)
        if self._obs_dev is None or self._obs_dev.dtype != self._obs_dtype:
            self._obs_dev = th.empty(
                (self.buffer_size, self.n_envs, *self.obs_shape),
                dtype=self._obs_dtype,
                device=self.device,
            )

    def add(self, obs, *args, **kwargs) -> None:
        assert self._obs_dev is not None
        # Discrete-obs reshape is unnecessary here: observations are a flat Box.
        row = th.as_tensor(obs, device=self.device).reshape(self.n_envs, *self.obs_shape)
        self._obs_dev[self.pos].copy_(row, non_blocking=True)
        super().add(np.empty((self.n_envs, 0), dtype=np.float32), *args, **kwargs)

    def get(self, batch_size: int | None = None) -> Generator:
        assert self.full, ""
        buffer_len = self.buffer_size * self.n_envs
        indices = np.random.permutation(buffer_len)

        if not self.generator_ready:
            for name in self._tensor_fields:
                flat = self.swap_and_flatten(getattr(self, name))
                if name in self._scalar_fields:
                    flat = flat.reshape(-1)
                setattr(self, name, flat)
            self.generator_ready = True
            # One H2D transfer per field per rollout — reused across all n_epochs
            # of get() calls until the next reset().
            self._gpu_fields = {name: self.to_torch(getattr(self, name)) for name in self._tensor_fields}

        if batch_size is None:
            batch_size = buffer_len

        idx_t = th.as_tensor(indices, device=self.device)
        start_idx = 0
        while start_idx < buffer_len:
            yield self._make_samples(idx_t[start_idx : start_idx + batch_size])
            start_idx += batch_size

    def _gather_obs(self, batch_idx: th.Tensor) -> th.Tensor:
        """Observation rows for flat (env-major) indices: flat = env * n_steps + step."""
        assert self._obs_dev is not None
        return self._obs_dev[batch_idx % self.buffer_size, batch_idx // self.buffer_size]

    def _make_samples(self, batch_idx: th.Tensor):
        raise NotImplementedError


class GpuPpoSampleMixin(_GpuSampleMixin):
    """Plain-PPO field set (no action_masks)."""

    _tensor_fields = ("actions", "values", "log_probs", "advantages", "returns")

    def _make_samples(self, batch_idx: th.Tensor) -> RolloutBufferSamples:
        g = self._gpu_fields
        return RolloutBufferSamples(
            observations=self._gather_obs(batch_idx),
            actions=g["actions"][batch_idx],
            old_values=g["values"][batch_idx],
            old_log_prob=g["log_probs"][batch_idx],
            advantages=g["advantages"][batch_idx],
            returns=g["returns"][batch_idx],
        )


class GpuMaskableSampleMixin(_GpuSampleMixin):
    """MaskablePPO field set (adds action_masks)."""

    _tensor_fields = ("actions", "values", "log_probs", "advantages", "returns", "action_masks")

    def _make_samples(self, batch_idx: th.Tensor) -> MaskableRolloutBufferSamples:
        g = self._gpu_fields
        return MaskableRolloutBufferSamples(
            observations=self._gather_obs(batch_idx),
            actions=g["actions"][batch_idx],
            old_values=g["values"][batch_idx],
            old_log_prob=g["log_probs"][batch_idx],
            advantages=g["advantages"][batch_idx],
            returns=g["returns"][batch_idx],
            action_masks=g["action_masks"][batch_idx],
        )
