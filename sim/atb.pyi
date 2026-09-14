# Type stub for the `atb` PyO3 extension module (compiled from sim/src/rl/pyo3.rs).
#
# The extension is a binary .so with no introspectable signatures, so IDEs and
# type checkers cannot see PyBatchEnv. This stub is the hand-maintained source of
# truth — keep it in sync with pyo3.rs when the FFI surface changes.
#
# Canonical copy lives here in the crate. A copy must also sit next to the
# installed module for the IDE to resolve it:
#     cp sim/atb.pyi rl/.venv/lib/python3.12/site-packages/atb/__init__.pyi
# (re-copy after `maturin develop` rebuilds the package).

import numpy as np
import numpy.typing as npt


class PyBatchEnv:
    def __init__(self, n_envs: int, config_path: str, seed: int | None = None) -> None: ...
    def n_envs(self) -> int: ...

    # ── Reset ──────────────────────────────────────────────────────────────
    def reset_all(self) -> bytearray: ...
    def reset_env(self, i: int) -> bytearray: ...
    # Returns a compact bytearray for just `indices`, in order (len(indices) *
    # obs_total() * 4 bytes) — not the full n_envs buffer.
    def reset_batch(self, indices: list[int]) -> bytearray: ...

    # ── Step ───────────────────────────────────────────────────────────────
    # Zero-copy step into caller-owned C-contiguous arrays (GIL released during the
    # step). Pass bool arrays for dones/masks as `.view(np.uint8)`. `scores` holds each
    # env's episode score after the step — read it for done envs before resetting.
    def step_batch_into(
        self,
        actions: npt.NDArray[np.uint32],   # (n,)
        obs: npt.NDArray[np.float32],      # (n, obs_total())
        rews: npt.NDArray[np.float32],     # (n,)
        dones: npt.NDArray[np.uint8],      # (n,)
        masks: npt.NDArray[np.uint8],      # (n, action_size())
        scores: npt.NDArray[np.uint32],    # (n,)
    ) -> None: ...
    # Parallel reset of every env with reset[i] != 0, writing into rows i of obs/masks.
    def reset_flagged_into(
        self,
        reset: npt.NDArray[np.uint8],      # (n,)
        obs: npt.NDArray[np.float32],      # (n, obs_total())
        masks: npt.NDArray[np.uint8],      # (n, action_size())
    ) -> None: ...
    # Greedy baseline bot's action per env into `out` (sim/src/engine/greedy.rs).
    # reserve > 0: sustainable variant leaving that many gold pieces per region.
    def greedy_actions_into(self, out: npt.NDArray[np.uint32], reserve: int = 0) -> None: ...
    # Renewable gold: regions emptied this episode, gold on map (read before resetting).
    def regrowth_stats_into(
        self, collapsed: npt.NDArray[np.uint32], stock: npt.NDArray[np.uint32]
    ) -> None: ...
    # Returns (obs_bytearray, rewards, dones); reshape obs to (n_envs, obs_total()).
    def step_batch(
        self, actions: list[int]
    ) -> tuple[bytearray, list[float], list[bool]]: ...
    def step_batch_auto_reset(
        self, actions: list[int]
    ) -> tuple[bytearray, list[float], list[bool]]: ...

    # ── MaskablePPO ────────────────────────────────────────────────────────
    # Flattened (n_envs * action_size()) row-major bool mask.
    def action_masks(self) -> list[bool]: ...

    # ── Telemetry (per-env, from the most recent step_batch) ───────────────
    # (chosen_gold_dist, is_cluster_action, own_region_had_gold, skipped_own_region)
    def decision_telemetry(
        self,
    ) -> tuple[list[int], list[bool], list[bool], list[bool]]: ...
    # Option length (sim ticks) per env — drives the SMDP γ^k discount.
    def option_ticks(self) -> list[int]: ...

    # ── Viewer state queries ───────────────────────────────────────────────
    def grid_size(self) -> tuple[int, int]: ...
    def get_tiles(self, i: int) -> list[int]: ...
    # (x, y, team, gold_carried, score)
    def get_agents(self, i: int) -> list[tuple[int, int, int, int, int]]: ...
    # (x, y, kind)
    def get_items(self, i: int) -> list[tuple[int, int, int]]: ...
    def get_tick(self, i: int) -> int: ...
    def get_match_ticks(self, i: int) -> int: ...

    # ── Trace capture (offline recorder; off by default) ───────────────────
    def set_trace(self, on: bool) -> None: ...
    # Flat per-tick trace for env i's most recent option; reshape (-1, trace_fields()).
    # Columns: tick, ax, ay, gold_carried, score, r_tick, r_pickup, r_deposit,
    #          r_wall, r_total, discount, gold_count.
    def get_trace(self, i: int) -> list[float]: ...
    # (tick, pickup, deposit, wall_hit, option_gamma)
    def reward_weights(self) -> tuple[float, float, float, float, float]: ...

    # ── Layout accessors (static) ──────────────────────────────────────────
    @staticmethod
    def obs_dim() -> int: ...
    @staticmethod
    def obs_total() -> int: ...
    @staticmethod
    def obs_shape() -> tuple[int, int, int]: ...
    @staticmethod
    def mm_shape() -> tuple[int, int, int]: ...
    @staticmethod
    def cluster_features() -> int: ...
    @staticmethod
    def action_size() -> int: ...
    @staticmethod
    def trace_fields() -> int: ...
