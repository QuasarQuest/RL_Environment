// src/rl/env.rs
//
// Rayon-parallel batch environment.
//
// Performance design:
//   - obs_flat: pre-allocated contiguous buffer (n_envs × OBS_TOTAL f32s).
//   - step_batch: each Rayon thread steps its env AND copies obs_buf directly
//     into its slot in obs_flat in one pass — no serial gather phase.
//   - rews/dones: written into pre-allocated Vecs via par_iter_mut — no
//     intermediate Vec<(f32,bool)> allocation per step.
//   - reset_all: same pattern — parallel reset + parallel obs copy.
//
// Previous design had three serial phases after the parallel sim step:
//   1. gather_obs()            — serial memcpy of all obs_bufs into obs_flat
//   2. results.iter().map(r)   — serial unzip into rews Vec
//   3. results.iter().map(d)   — serial unzip into dones Vec
// All three are now absorbed into the single parallel step pass.
//
// Scaling note: gather was O(n_envs × OBS_TOTAL) serial memcpy. With
// OBS_TOTAL = 8692 (7500 crop + 1156 minimap + 36 cluster) at n_envs = 256
// that is ~2.2M f32 copies (~8.9MB) per step. The obs copy is now distributed
// across Rayon threads, each writing its own non-overlapping OBS_TOTAL-float
// slice of obs_flat (well above a cache line, so no false sharing on obs; the
// adjacent single-element writes into rews/dones can share a line only at the
// handful of thread-chunk boundaries — negligible vs the sim step).

use rayon::prelude::*;
use crate::rl::action::ACTION_SIZE;
use crate::rl::obs::OBS_TOTAL;
use crate::engine::SimCore;
use crate::world::tile::Tile;

pub struct BatchEnv {
    pub envs:     Vec<SimCore>,
    pub obs_flat: Vec<f32>,    // n_envs * OBS_TOTAL, pre-allocated
    masks:        Vec<bool>,   // n_envs * ACTION_SIZE, pre-allocated (MaskablePPO)
    rews:         Vec<f32>,    // pre-allocated reward buffer
    dones:        Vec<bool>,   // pre-allocated done buffer

    // Per-env decision telemetry from the most recent step_batch (see
    // SimCore::DecisionTelem). Gathered serially after the parallel step — n_envs
    // is small, so this is negligible vs the sim work.
    dec_dist:         Vec<i32>,
    dec_is_cluster:   Vec<bool>,
    dec_own_has_gold: Vec<bool>,
    dec_skipped:      Vec<bool>,

    // Per-env option length (sim ticks) from the most recent step — drives the
    // SMDP γ^k cross-option discount on the Python side.
    option_ticks: Vec<u64>,
}

impl BatchEnv {
    /// `seed`: base RNG seed — env `i` gets `seed + i`, so a seeded batch is fully
    /// reproducible while envs stay decorrelated. `None` → OS entropy per env.
    pub fn new(n_envs: usize, config_path: String, seed: Option<u64>) -> Self {
        let envs = (0..n_envs)
            .map(|i| SimCore::new_with_seed(&config_path, seed.map(|s| s + i as u64)))
            .collect();
        let obs_flat = vec![0.0f32; n_envs * OBS_TOTAL];
        let masks    = vec![false; n_envs * ACTION_SIZE];
        let rews     = vec![0.0f32; n_envs];
        let dones    = vec![false;  n_envs];
        let mut this = Self {
            envs, obs_flat, masks, rews, dones,
            dec_dist:         vec![-1; n_envs],
            dec_is_cluster:   vec![false; n_envs],
            dec_own_has_gold: vec![false; n_envs],
            dec_skipped:      vec![false; n_envs],
            option_ticks:     vec![1; n_envs],
        };
        this.refresh_masks();
        this
    }

    pub fn n_envs(&self) -> usize { self.envs.len() }

    /// Current per-env action masks, flattened (n_envs × ACTION_SIZE row-major).
    pub fn action_masks(&self) -> &[bool] { &self.masks }

    /// Recompute every env's action mask from its current state.
    fn refresh_masks(&mut self) {
        self.envs
            .par_iter()
            .zip(self.masks.par_chunks_mut(ACTION_SIZE))
            .for_each(|(env, slot)| slot.copy_from_slice(&env.action_mask()));
    }

    // ── Reset ──────────────────────────────────────────────────────────────────

    /// Reset all envs in parallel and write obs + masks into the flat buffers.
    pub fn reset_all(&mut self) {
        self.envs
            .par_iter_mut()
            .zip(self.obs_flat.par_chunks_mut(OBS_TOTAL))
            .zip(self.masks.par_chunks_mut(ACTION_SIZE))
            .for_each(|((env, obs_slot), mask_slot)| {
                env.reset();
                obs_slot.copy_from_slice(&env.obs_buf);
                mask_slot.copy_from_slice(&env.action_mask());
            });
    }

    /// Reset a single env and update its slot in obs_flat + masks.
    /// Called serially from Python on individual done envs — no parallelism needed.
    pub fn reset_env(&mut self, i: usize) {
        self.envs[i].reset();
        let start = i * OBS_TOTAL;
        self.obs_flat[start..start + OBS_TOTAL].copy_from_slice(&self.envs[i].obs_buf);
        let mstart = i * ACTION_SIZE;
        self.masks[mstart..mstart + ACTION_SIZE].copy_from_slice(&self.envs[i].action_mask());
    }

    /// Reset multiple envs in one call. The reset itself is cheap (see reset_env) —
    /// this exists to collapse what would otherwise be one PyO3/FFI call per done env
    /// (measured ~120us/call, dominated by call overhead, not the reset) into one call
    /// per step_wait. `indices` are assumed distinct (they come from `dones`, which
    /// each env sets at most once per step).
    pub fn reset_batch(&mut self, indices: &[usize]) {
        for &i in indices {
            self.reset_env(i);
        }
    }

    // ── Step ───────────────────────────────────────────────────────────────────

    /// Step all envs in parallel. Returns (&rews, &dones).
    ///
    /// Each Rayon thread:
    ///   1. steps its SimCore  (sim logic + obs_buf written inside env.step())
    ///   2. copies obs_buf → its slice of obs_flat  (cache-hot, same thread)
    ///   3. writes reward and done into pre-allocated output slices
    ///
    /// No serial gather pass, no intermediate Vec<(f32,bool)> allocation.
    pub fn step_batch(&mut self, actions: &[u32]) -> (&[f32], &[bool]) {
        // A short `actions` would make the zip silently truncate, leaving the
        // tail envs unstepped with stale rews/dones — catch that in debug builds.
        debug_assert_eq!(
            actions.len(), self.envs.len(),
            "actions length ({}) must equal n_envs ({})", actions.len(), self.envs.len()
        );

        self.envs
            .par_iter_mut()
            .zip(actions.par_iter())
            .zip(self.obs_flat.par_chunks_mut(OBS_TOTAL))
            .zip(self.masks.par_chunks_mut(ACTION_SIZE))
            .zip(self.rews.par_iter_mut())
            .zip(self.dones.par_iter_mut())
            .for_each(|(((((env, &a), obs_slot), mask_slot), rew), done)| {
                // Temporally-extended option execution (semi-MDP). See SimCore::step_option.
                let (r, d) = env.step_option(a);
                obs_slot.copy_from_slice(&env.obs_buf);
                mask_slot.copy_from_slice(&env.action_mask());
                *rew  = r;
                *done = d;
            });

        // Gather per-env decision telemetry + option length from this step
        // (serial; n_envs small).
        for (i, env) in self.envs.iter().enumerate() {
            let t = env.last_decision();
            self.dec_dist[i]         = t.chosen_dist;
            self.dec_is_cluster[i]   = t.is_cluster;
            self.dec_own_has_gold[i] = t.own_has_gold;
            self.dec_skipped[i]      = t.skipped_own;
            self.option_ticks[i]     = env.last_option_ticks();
        }

        (&self.rews, &self.dones)
    }

    /// `step_batch` writing straight into caller-owned buffers (Python numpy/pinned
    /// memory, see pyo3.rs `step_batch_into`) instead of the internal ones — no
    /// per-step allocation and no copy-out at the FFI boundary. Row layouts match
    /// `step_batch`; `dones`/`masks` are 0/1 bytes. `scores[i]` is env i's episode
    /// score after this step (read it for done envs before resetting them).
    /// The internal mask/reward/done buffers and telemetry are kept in sync, so the
    /// accessor methods stay valid.
    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_into(
        &mut self,
        actions: &[u32],
        obs:     &mut [f32],
        rews:    &mut [f32],
        dones:   &mut [u8],
        masks:   &mut [u8],
        scores:  &mut [u32],
    ) {
        let n = self.envs.len();
        assert!(actions.len() == n && obs.len() == n * OBS_TOTAL && rews.len() == n
            && dones.len() == n && masks.len() == n * ACTION_SIZE && scores.len() == n,
            "step_batch_into: buffer sizes do not match n_envs={n}");

        self.envs
            .par_iter_mut()
            .zip(actions.par_iter())
            .zip(obs.par_chunks_mut(OBS_TOTAL))
            .zip(masks.par_chunks_mut(ACTION_SIZE))
            .zip(rews.par_iter_mut())
            .zip(dones.par_iter_mut())
            .zip(scores.par_iter_mut())
            .for_each(|((((((env, &a), obs_slot), mask_slot), rew), done), score)| {
                let (r, d) = env.step_option(a);
                obs_slot.copy_from_slice(&env.obs_buf);
                for (dst, &m) in mask_slot.iter_mut().zip(env.action_mask().iter()) {
                    *dst = m as u8;
                }
                *rew   = r;
                *done  = d as u8;
                *score = env.agents[0].score;
            });

        for (i, env) in self.envs.iter().enumerate() {
            let t = env.last_decision();
            self.dec_dist[i]         = t.chosen_dist;
            self.dec_is_cluster[i]   = t.is_cluster;
            self.dec_own_has_gold[i] = t.own_has_gold;
            self.dec_skipped[i]      = t.skipped_own;
            self.option_ticks[i]     = env.last_option_ticks();
            self.rews[i]             = rews[i];
            self.dones[i]            = dones[i] != 0;
        }
        for (dst, &m) in self.masks.iter_mut().zip(masks.iter()) {
            *dst = m != 0;
        }
    }

    /// Reset every env with `reset[i] != 0` — in parallel — writing each one's fresh
    /// obs and mask into its row of the caller-owned `obs` / `masks` buffers (other
    /// rows untouched). Envs are independent (own RNG), so the result is identical to
    /// resetting them one by one.
    pub fn reset_flagged_into(&mut self, reset: &[u8], obs: &mut [f32], masks: &mut [u8]) {
        let n = self.envs.len();
        assert!(reset.len() == n && obs.len() == n * OBS_TOTAL && masks.len() == n * ACTION_SIZE,
            "reset_flagged_into: buffer sizes do not match n_envs={n}");
        self.envs
            .par_iter_mut()
            .zip(reset.par_iter())
            .zip(obs.par_chunks_mut(OBS_TOTAL))
            .zip(masks.par_chunks_mut(ACTION_SIZE))
            .zip(self.masks.par_chunks_mut(ACTION_SIZE))
            .for_each(|((((env, &flag), obs_slot), mask_slot), internal_mask)| {
                if flag == 0 { return; }
                env.reset();
                obs_slot.copy_from_slice(&env.obs_buf);
                let m = env.action_mask();
                internal_mask.copy_from_slice(&m);
                for (dst, &v) in mask_slot.iter_mut().zip(m.iter()) {
                    *dst = v as u8;
                }
            });
    }

    /// Greedy baseline bot's action for every env (see engine/greedy.rs), computed in
    /// parallel into `out` (length n_envs). Valid under each env's current action mask.
    /// `reserve` > 0 selects the sustainable variant (leaves that many pieces per region).
    pub fn greedy_actions_into(&self, out: &mut [u32], reserve: u32) {
        assert_eq!(out.len(), self.envs.len(), "greedy_actions_into: out must have n_envs entries");
        self.envs
            .par_iter()
            .zip(out.par_iter_mut())
            .for_each(|(env, a)| *a = env.greedy_action_with_reserve(reserve));
    }

    /// Per-env renewable-gold statistics (see SimCore::regrowth_stats): regions emptied
    /// this episode and gold on the map. Read for done envs before resetting them.
    pub fn regrowth_stats_into(&self, collapsed: &mut [u32], stock: &mut [u32]) {
        assert!(collapsed.len() == self.envs.len() && stock.len() == self.envs.len(),
            "regrowth_stats_into: buffers must have n_envs entries");
        for ((env, c), s) in self.envs.iter().zip(collapsed.iter_mut()).zip(stock.iter_mut()) {
            (*c, *s) = env.regrowth_stats();
        }
    }

    /// Per-env decision telemetry from the most recent `step_batch`:
    /// (chosen_gold_distance, is_cluster_action, own_region_had_gold, skipped_own_region).
    pub fn decision_telemetry(&self) -> (&[i32], &[bool], &[bool], &[bool]) {
        (&self.dec_dist, &self.dec_is_cluster, &self.dec_own_has_gold, &self.dec_skipped)
    }

    /// Per-env option length (sim ticks) from the most recent `step_batch`.
    pub fn option_ticks(&self) -> &[u64] { &self.option_ticks }

    // ── Trace capture (offline recorder; off by default) ─────────────────────────

    /// Enable/disable per-tick trace capture on every env.
    pub fn set_trace(&mut self, on: bool) {
        for env in &mut self.envs { env.set_trace(on); }
    }

    /// Flatten env `i`'s most-recent-option trace into a row-major f32 buffer
    /// (`TRACE_FIELDS` columns per tick). Empty unless tracing is enabled.
    pub fn trace_flat(&self, i: usize) -> Vec<f32> {
        let trace = self.envs[i].trace();
        let mut out = Vec::with_capacity(trace.len() * crate::engine::TRACE_FIELDS);
        for r in trace {
            out.push(r.tick as f32);
            out.push(r.ax as f32);
            out.push(r.ay as f32);
            out.push(r.gold_carried as f32);
            out.push(r.score as f32);
            out.push(r.r_tick);
            out.push(r.r_pickup);
            out.push(r.r_deposit);
            out.push(r.r_wall);
            out.push(r.r_total);
            out.push(r.discount);
            out.push(r.gold_count as f32);
        }
        out
    }

    /// Reward weights (tick, pickup, deposit, wall_hit, option_gamma) from env 0.
    pub fn reward_weights(&self) -> (f32, f32, f32, f32, f32) {
        self.envs[0].reward_weights()
    }

    // ── Viewer state queries ───────────────────────────────────────────────────

    pub fn grid_size(&self) -> (usize, usize) {
        (self.envs[0].grid.width, self.envs[0].grid.height)
    }

    pub fn get_tiles(&self, i: usize) -> Vec<u8> {
        self.envs[i].grid.iter().map(|(_, _, tile)| match tile {
            Tile::Free        => 0,
            Tile::Obstacle    => 1,
            Tile::Base(t)     => 10 + t,
            Tile::SafeZone(t) => 20 + t,
        }).collect()
    }

    pub fn get_agents(&self, i: usize) -> Vec<(i32, i32, u8, u8, u32)> {
        self.envs[i].agents.iter()
            .map(|a| (a.pos.x, a.pos.y, a.team, a.gold_carried, a.score))
            .collect()
    }

    pub fn get_items(&self, i: usize) -> Vec<(i32, i32, u8)> {
        self.envs[i].items.iter()
            .map(|it| (it.pos.x, it.pos.y, it.kind.code()))
            .collect()
    }

    pub fn get_tick(&self, i: usize) -> u64        { self.envs[i].tick }
    pub fn get_match_ticks(&self, i: usize) -> u64 { self.envs[i].match_ticks() }
}