// src/engine/greedy.rs
//
// Greedy scripted baseline for the single-agent gold rush.
//
// It plays through the SAME interface as the RL policy — one high-level option per
// decision, chosen from the action mask — so "agent vs bot" compares decision quality
// only; movement (A*) is identical. The rules, in priority order:
//
//   1. Bank when full, or when carrying gold and the match clock only leaves time to
//      walk home.
//   2. Bank instead of fetching more gold when a pickup-and-return would overrun the
//      clock (the carried gold would otherwise never score).
//   3. Take the multiplier (doubles the next deposit) or a speed boost when it is at
//      most as far as the nearest gold.
//   4. Go to the nearest reachable gold (its region's committed target IS that gold).
//   5. Otherwise bank what is carried, else wait.
//
// `greedy_action_with_reserve(r)` is the same bot but treats a region as depleted once
// it holds `r` or fewer pieces — the "sustainable" baseline for renewable gold
// (engine/regrowth.rs). With nothing eligible it banks, then waits if Wait is legal,
// and only harvests below the reserve when no other action exists.
//
// "Near" is true path distance (BFS around walls), and travel time accounts for the
// movement cadence: one tile every tick while speed-boosted, every other tick without.

use crate::config::AGENT_MAX_GOLD;
use crate::entity::item::ItemKind;
use crate::rl::action::{ACTION_BASE, ACTION_MULT, ACTION_SPEED, ACTION_WAIT, CLUSTER_K};
use crate::world::coords::GridPos;

use super::clusters::find_clusters;
use super::{nav, SimCore};

/// Extra ticks of slack in the "can I still make it home" checks.
const CLOCK_MARGIN: i64 = 2;

impl SimCore {
    /// The greedy baseline's action for the current decision point (always valid under
    /// `action_mask`). Deterministic given the state.
    pub fn greedy_action(&self) -> u32 {
        self.greedy_action_with_reserve(0)
    }

    /// Greedy bot that leaves `reserve` gold pieces in every region (see module docs).
    pub fn greedy_action_with_reserve(&self, reserve: u32) -> u32 {
        let mask = self.action_mask();
        let valid = |a: u32| mask[a as usize];
        let agent = &self.agents[0];

        let computed;
        let dist: &[i32] = if self.obs_cache_pos == Some(agent.pos) {
            &self.obs_dist
        } else {
            computed = nav::dist_field(&self.grid, agent.pos);
            &computed
        };
        let path = |p: GridPos| nav::dist_at(dist, &self.grid, p);

        // Ticks to walk `tiles`: boosted tiles cost 1 tick while the buff lasts, the rest 2.
        let travel = |tiles: i32, speed_left: i64| -> i64 {
            let tiles = tiles as i64;
            let fast = tiles.min(speed_left);
            fast + 2 * (tiles - fast)
        };
        let speed_left = agent.speed_buff as i64;
        let remaining = self.match_ticks.saturating_sub(self.tick) as i64;
        let carrying = agent.gold_carried;

        // 1. Full, or the clock only leaves time to walk home.
        if carrying > 0 && valid(ACTION_BASE) {
            let to_base = path(agent.base_pos).map_or(i64::MAX / 4, |d| travel(d, speed_left));
            if carrying >= AGENT_MAX_GOLD || to_base + CLOCK_MARGIN >= remaining {
                return ACTION_BASE;
            }
        }

        // Nearest reachable gold across all regions whose action is valid.
        let computed_clusters;
        let clusters = if self.obs_cache_pos == Some(agent.pos) {
            &self.obs_clusters
        } else {
            computed_clusters =
                find_clusters(&self.gold_positions, self.grid.width as i32, self.grid.height as i32);
            &computed_clusters
        };
        let nearest_in = |eligible: &dyn Fn(usize) -> bool| {
            (0..CLUSTER_K)
                .filter(|&k| valid(k as u32) && eligible(k))
                .filter_map(|k| {
                    let g = clusters[k].as_ref()?.nearest_reachable_gold(dist, &self.grid)?;
                    Some((path(g)?, k, g))
                })
                .min_by_key(|&(d, k, _)| (d, k))
        };
        let above_reserve =
            |k: usize| clusters[k].as_ref().is_some_and(|c| c.count() as u32 > reserve);
        let nearest_gold = nearest_in(&above_reserve);

        // 2. A pickup-and-return would overrun the clock: bank what we have.
        if carrying > 0 && valid(ACTION_BASE) {
            if let Some((d_gold, _, g)) = nearest_gold {
                let from_base = nav::dist_field(&self.grid, agent.base_pos);
                let gold_to_base = nav::dist_at(&from_base, &self.grid, g).unwrap_or(i32::MAX / 4);
                let there = travel(d_gold, speed_left);
                let back = travel(gold_to_base, (speed_left - there).max(0));
                if there + back + CLOCK_MARGIN >= remaining {
                    return ACTION_BASE;
                }
            }
        }

        // 3. Buffs no farther than the nearest gold (the mask already requires them to be
        //    reachable, and the multiplier to not be held yet).
        let gold_d = nearest_gold.map_or(i32::MAX, |(d, _, _)| d);
        let nearest_item = |kind: ItemKind| {
            self.items.iter()
                .filter(|it| it.kind == kind)
                .filter_map(|it| path(it.pos))
                .min()
        };
        if valid(ACTION_MULT) && nearest_item(ItemKind::Multiplier).is_some_and(|d| d <= gold_d) {
            return ACTION_MULT;
        }
        if valid(ACTION_SPEED) && agent.speed_buff == 0
            && nearest_item(ItemKind::Speed).is_some_and(|d| d <= gold_d)
        {
            return ACTION_SPEED;
        }

        // 4. Nearest gold.
        if let Some((_, k, _)) = nearest_gold {
            return k as u32;
        }

        // 5. Nothing to collect above the reserve: bank, else wait for regrowth, else
        //    (Wait not legal) take the nearest gold anyway.
        if carrying > 0 && valid(ACTION_BASE) {
            return ACTION_BASE;
        }
        if valid(ACTION_WAIT) {
            return ACTION_WAIT;
        }
        nearest_in(&|_| true).map_or(ACTION_WAIT, |(_, k, _)| k as u32)
    }
}

#[cfg(test)]
mod tests {
    use crate::engine::SimCore;
    use crate::rl::action::{ACTION_SIZE, ACTION_WAIT};

    fn stage_config(stage: u32) -> String {
        format!("{}/../assets/world/config_stage{stage}.ron", env!("CARGO_MANIFEST_DIR"))
    }

    /// Play `episodes` full episodes with `pick` and return the mean final score.
    fn mean_score(stage: u32, seed: u64, episodes: usize, mut pick: impl FnMut(&SimCore, u64) -> u32) -> f64 {
        let mut total = 0u64;
        for ep in 0..episodes {
            let mut sim = SimCore::new_with_seed(&stage_config(stage), Some(seed + ep as u64));
            let mut step = 0u64;
            loop {
                let a = pick(&sim, step);
                assert!(sim.action_mask()[a as usize], "chose masked action {a}");
                step += 1;
                let (_, done) = sim.step_option(a);
                if done { break; }
            }
            total += sim.agents[0].score as u64;
        }
        total as f64 / episodes as f64
    }

    #[test]
    fn wait_only_when_idle_demotes_wait_to_fallback() {
        // The stage configs enable the flag (assets/world/config_stage*.ron).
        let text = std::fs::read_to_string(stage_config(1)).unwrap();
        assert!(text.contains("wait_only_when_idle: true"), "stage 1 config no longer enables the flag");
        let mut sim = SimCore::new_with_seed(&stage_config(1), Some(5));
        for _ in 0..300 {
            let mask = sim.action_mask();
            let others = mask.iter().enumerate().any(|(a, &m)| m && a != ACTION_WAIT as usize);
            assert!(mask.iter().any(|&m| m), "no legal action");
            assert_eq!(mask[ACTION_WAIT as usize], !others, "Wait must be legal exactly when nothing else is");
            let (_, done) = sim.step_option(sim.greedy_action());
            if done { sim.reset(); }
        }
    }

    fn regrowth_world(extra: &str) -> std::path::PathBuf {
        let text = std::fs::read_to_string(stage_config(1)).unwrap()
            .replace("wait_only_when_idle: true,", &format!("wait_only_when_idle: false,\n    {extra}"));
        let path = std::env::temp_dir().join(format!("atb_regrowth_{}_{}.ron", std::process::id(), extra.len()));
        std::fs::write(&path, text).unwrap();
        path
    }

    #[test]
    fn wait_lasts_wait_ticks() {
        let path = regrowth_world("wait_ticks: 16,");
        let mut sim = SimCore::new_with_seed(path.to_str().unwrap(), Some(9));
        let (_, done) = sim.step_option(ACTION_WAIT);
        assert!(!done);
        // A spawned item under the agent could end the wait early; the base pocket is item-free.
        assert_eq!(sim.last_option_ticks(), 16);
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn reserve_bot_leaves_the_reserve_and_greedy_strips_regions() {
            let path = regrowth_world(
            "wait_ticks: 16,\n    gold_regrowth: Some(( capacity: 12, rate: 0.0, initial_fill: (0.5, 0.5) )),");
        // (regions emptied, gold left on the map) over a few episodes.
        let run = |reserve: u32| {
            let (mut collapsed, mut stock) = (0u32, 0u32);
            for seed in 0..6 {
                let mut sim = SimCore::new_with_seed(path.to_str().unwrap(), Some(seed));
                loop {
                    let a = sim.greedy_action_with_reserve(reserve);
                    assert!(sim.action_mask()[a as usize]);
                    let (_, done) = sim.step_option(a);
                    if done { break; }
                }
                let (c, s) = sim.regrowth_stats();
                collapsed += c;
                stock += s;
            }
            (collapsed, stock)
        };
        // rate 0: nothing regrows, so only the bot's choices protect a region. The reserve
        // is not absolute — walking over gold picks it up, so A* routes through a region
        // can still take a piece — but it must clearly preserve more gold than greedy.
        let (collapsed_greedy, stock_greedy) = run(0);
        let (collapsed_reserve, stock_reserve) = run(4);
        eprintln!("greedy: collapsed {collapsed_greedy} stock {stock_greedy} | reserve 4: collapsed {collapsed_reserve} stock {stock_reserve}");
        assert!(collapsed_reserve < collapsed_greedy, "reserve bot emptied as many regions as greedy");
        assert!(stock_reserve > stock_greedy, "reserve bot left no more gold than greedy");
        std::fs::remove_file(path).ok();
    }

    #[test]
    fn greedy_is_valid_deterministic_and_beats_random() {
        for stage in [1, 3] {
            let greedy = mean_score(stage, 100, 12, |sim, _| sim.greedy_action());
            let again = mean_score(stage, 100, 12, |sim, _| sim.greedy_action());
            assert_eq!(greedy, again, "greedy bot is not deterministic");

            // Masked-uniform random policy (xorshift over the step counter).
            let random = mean_score(stage, 100, 12, |sim, step| {
                let mask = sim.action_mask();
                let mut x = step.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                loop {
                    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                    let a = (x % ACTION_SIZE as u64) as usize;
                    if mask[a] { return a as u32; }
                }
            });
            assert!(greedy > random * 1.5, "stage {stage}: greedy {greedy:.1} vs random {random:.1}");
        }
    }
}
