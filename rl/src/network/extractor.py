"""Feature extractor networks for ATB observations (single-agent gold rush).

Both extractors consume a flat float32 buffer of shape (OBS_TOTAL,) = (8692,):
  [0    : 7500)   main egocentric crop  — (12, 25, 25) logically
  [7500 : 8656)   minimap               — (4, 17, 17) logically
  [8656 : 8692)   cluster features      — (36,) = 9 regions × (dx, dy, pathdist, count)

Channel layout (sim/src/rl/obs.rs is authoritative):
  Spatial:
    0  OOB           out-of-bounds padding
    1  BASE          own base tile
    2  GOLD          gold item
    3  OBSTACLE      impassable wall
    4  SPEED         speed-boost item (1.0 where present)
    5  MULT          score-multiplier item
  Broadcast:
    6  CARRYING        gold carried
    7  BASE_DX         direction to own base X
    8  BASE_DY         direction to own base Y
    9  TIME_REMAINING  fraction of match left ∈ [0,1]
    10 SPEED_REMAINING speed buff ticks left ∈ [0,1]
    11 MULT_CHARGE     1.0 while a multiplier charge is held (spent at deposit)

  Minimap channels (4, 17, 17):
    0  MM_OBSTACLE   1  MM_GOLD   2  MM_SPEED   3  MM_MULT

  Cluster features (36 floats = 9 regions × [dx_norm, dy_norm, pathdist_norm, count_norm]):
    One entry per fixed 3×3 map region; zero for regions with no gold. dx/dy point to
    the region's PATH-nearest gold (BFS around walls) and pathdist_norm is that true
    travel distance — so distance perception stays correct around obstacles.
    Region k is a stable spatial slot (sim/src/engine/clusters.rs).

Slim architecture (v2)
----------------------
Original had 13.9M parameters — 83% in a single FC stack (10816→1024→512→256).
For a 50×50 gold-rush with 13 discrete actions this is ~9× oversized vs
comparable SOTA work (Griddly 1v1: ~500k–1M, Neural MMO 128-agent: ~2–4M).

Key changes vs original:
  crop_cnn  : added a 4th Conv(64→64, stride=2, pad=1)
              spatial: 25×25 → 13×13 → 7×7  (flat: 10816 → 3136)
  crop_head : 10816→1024→512→256  →  3136→256  (single Linear + LN)
  mm_cnn    : added stride=2 to 2nd conv
              spatial: 17×17 → 17×17 → 8×8  (flat: 7200 → 2048)
  mm_head   : 7200→128  →  2048→128  (same output, cheaper input)

Parameter counts (features_dim=256):
  Component    Original     Slim       Factor
  crop_cnn       59,488     96,416     (4th conv added)
  crop_head  11,733,248    803,584     14.6×
  mm_cnn          5,088      5,088     —
  mm_head       921,984    262,528      3.5×
  cluster           416        416     —
  fusion        107,264    107,264     —
  ─────────────────────────────────────────
  TOTAL      12,827,488  1,275,296     10.1×

Architecture is fixed across all 6 curriculum stages — sized for stage 6
self-play, which is still well within the 1–2M param SOTA sweet spot.
(Dev box is an RTX 4070 Laptop + i9-13900HX; stage-1 PPO is GPU-update-bound.)
"""
from __future__ import annotations

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

# ── Observation layout (must match sim/src/rl/obs.rs) ────────────────────────
# Single-agent gold rush. Crop channels: OOB, BASE, GOLD, OBSTACLE, SPEED, MULT,
# CARRYING, BASE_DX, BASE_DY, TIME_REMAINING, SPEED_REM, MULT_CHARGE.

OBS_CHANNELS = 12  # Slow + Trap removed (-4 vs the old 16); see sim/src/rl/obs.rs
OBS_CROP_H = 25
OBS_CROP_W = 25
OBS_CROP_DIM = OBS_CHANNELS * OBS_CROP_H * OBS_CROP_W  # 7500

MM_CHANNELS = 4   # obstacle, gold, speed, mult
MM_H = 17
MM_W = 17
MM_DIM = MM_CHANNELS * MM_H * MM_W  # 1156

CLUSTER_K = 9  # fixed 3×3 spatial region grid (see sim/src/engine/clusters.rs)
REGION_COLS = 3
REGION_ROWS = 3
CLUSTER_COUNT_NORM = 25.0  # matches sim/src/engine/obs.rs
CLUSTER_FEATURES = CLUSTER_K * 4  # 36 — 9 regions × [dx, dy, pathdist, count]

OBS_TOTAL = OBS_CROP_DIM + MM_DIM + CLUSTER_FEATURES  # 8692

# Action space size and names. Must match sim/src/rl/action.rs (CLUSTER_K region-nav
# slots + NavigateToBase + NavigateToSpeed + NavigateToMultiplier + Wait).
ACTION_SIZE = CLUSTER_K + 4  # 13
ACTION_NAMES: list[str] = (
    [f"NavCluster{k}" for k in range(CLUSTER_K)]
    + ["NavBase", "NavSpeed", "NavMultiplier", "Wait"]
)


# ── CNN + minimap + cluster extractor (slim v2) ───────────────────────────────

class AtbCnnExtractor(BaseFeaturesExtractor):
    """Three-branch extractor for egocentric crop, global minimap, and cluster features.

    Input: flat (OBS_TOTAL,) = (8692,) buffer — split internally.

    Crop branch  (12, 25, 25):
      Conv(12→32, 3×3, pad=1, s=1) → ReLU   # (32, 25, 25)
      Conv(32→64, 3×3, pad=1, s=1) → ReLU   # (64, 25, 25)
      Conv(64→64, 3×3, pad=1, s=2) → ReLU   # (64, 13, 13)
      Conv(64→64, 3×3, pad=1, s=2) → ReLU   # (64,  7,  7)  ← new
      Flatten → Linear(3136→256) → LayerNorm(256) → ReLU

    Minimap branch (4, 17, 17):
      Conv(4→16,  3×3, pad=1, s=1) → ReLU   # (16, 17, 17)
      Conv(16→32, 3×3, s=2)        → ReLU   # (32,  8,  8)  ← stride-2 added
      Flatten → Linear(2048→128) → LayerNorm(128) → ReLU

    Cluster branch (36,):
      Linear(36→32) → ReLU

    Fusion:
      cat([256, 128, 32]) → Linear(416→features_dim) → LayerNorm → ReLU
    """

    def __init__(
            self,
            observation_space: gym.spaces.Box,
            features_dim: int = 256,
            amp: bool = True,
            channels_last: bool = True,
    ):
        """
        amp          : run the CNN/linear trunk under bf16 autocast on CUDA (output is
                       cast back to float32, so heads, log-probs and losses stay fp32).
                       Measured 28.8 → 14.9 ms per PPO gradient step (batch 2048).
        channels_last: NHWC conv layout — the cuDNN fast path for mixed precision.
                       With amp: 14.9 → 9.8 ms per gradient step.
        Both are no-ops on CPU (e.g. ONNX export, the trace recorder).
        """
        super().__init__(observation_space, features_dim)
        self.amp = amp
        self.channels_last = channels_last

        # ── Crop CNN ──────────────────────────────────────────────────────────
        # 4 convs: 25×25 → 25×25 → 25×25 → 13×13 → 7×7
        # flat output: 64 × 7 × 7 = 3136
        self.crop_cnn = nn.Sequential(
            nn.Conv2d(OBS_CHANNELS, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            crop_flat = self.crop_cnn(
                torch.zeros(1, OBS_CHANNELS, OBS_CROP_H, OBS_CROP_W)
            ).shape[1]
        # Single FC layer: 3136 → features_dim — no intermediate bottleneck needed
        self.crop_head = nn.Sequential(
            nn.Linear(crop_flat, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
        )

        # ── Minimap CNN ───────────────────────────────────────────────────────
        # stride=2 on 2nd conv: 17×17 → 17×17 → 8×8, flat = 32×8×8 = 2048
        self.mm_cnn = nn.Sequential(
            nn.Conv2d(MM_CHANNELS, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            mm_flat = self.mm_cnn(
                torch.zeros(1, MM_CHANNELS, MM_H, MM_W)
            ).shape[1]
        self.mm_head = nn.Sequential(
            nn.Linear(mm_flat, 128), nn.LayerNorm(128), nn.ReLU(),
        )

        # ── Cluster MLP ───────────────────────────────────────────────────────
        self.cluster_head = nn.Sequential(
            nn.Linear(CLUSTER_FEATURES, 32), nn.ReLU(),
        )

        # ── Fusion ────────────────────────────────────────────────────────────
        self.fusion = nn.Sequential(
            nn.Linear(features_dim + 128 + 32, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
        )

        # Conv weights switch to NHWC lazily on the first CUDA forward: SB3's orthogonal
        # init (policy _build, after this constructor) cannot handle NHWC strides. The
        # conversion keeps the same Parameter objects, so an existing optimizer is fine.
        self._nhwc_weights = False

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        crop = obs[:, :OBS_CROP_DIM].reshape(-1, OBS_CHANNELS, OBS_CROP_H, OBS_CROP_W)
        mm = obs[:, OBS_CROP_DIM:OBS_CROP_DIM + MM_DIM].reshape(-1, MM_CHANNELS, MM_H, MM_W)
        # Bounded end (…+ CLUSTER_FEATURES, == OBS_TOTAL) rather than an open `[X:]`
        # slice: the open form traces to an ONNX Slice with ends=INT64_MAX, leaving
        # the cluster_head Gemm's input dim symbolic so tract (the viewer's runtime)
        # fails graph analysis. A concrete end keeps the shape static for tract.
        cl = obs[:, OBS_CROP_DIM + MM_DIM:OBS_CROP_DIM + MM_DIM + CLUSTER_FEATURES]

        fast = obs.is_cuda
        if fast and self.channels_last:
            if not self._nhwc_weights:
                for conv in (m for m in self.modules() if isinstance(m, nn.Conv2d)):
                    conv.weight.data = conv.weight.data.contiguous(memory_format=torch.channels_last)
                self._nhwc_weights = True
            crop = crop.contiguous(memory_format=torch.channels_last)
            mm = mm.contiguous(memory_format=torch.channels_last)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=fast and self.amp):
            crop_feat = self.crop_head(self.crop_cnn(crop))
            mm_feat = self.mm_head(self.mm_cnn(mm))
            cl_feat = self.cluster_head(cl)
            fused = self.fusion(torch.cat([crop_feat, mm_feat, cl_feat], dim=1))

        return fused.float()
