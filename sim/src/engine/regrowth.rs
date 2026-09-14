// src/engine/regrowth.rs
//
// Gold as a renewable resource (WorldConfig::gold_regrowth).
//
// The map's CLUSTER_K fixed regions — the same regions the policy navigates to —
// each hold a stock of gold that grows logistically: every tick a region with stock
// `s` gains one piece with probability `rate · s · (1 − s / capacity)`. Growth peaks
// at half capacity and is zero at `s = 0`, so a region the agent strips bare stays
// empty for the rest of the episode. Greedy harvesting maximises gold now; leaving a
// reserve keeps regions productive. Whether a policy discovers the second strategy on
// its own is the experiment.

use rand::rngs::SmallRng;
use rand::RngExt;
use rustc_hash::FxHashSet;

use crate::entity::agent::AgentState;
use crate::entity::item::{ItemKind, ItemState};
use crate::rl::action::CLUSTER_K;
use crate::world::{config::RegrowthConfig, coords::GridPos, grid::Grid, tile::Tile};

use super::clusters::region_of;

/// Gold pieces per region, indexed like the policy's region actions.
pub fn region_counts(items: &[ItemState], grid: &Grid) -> [u32; CLUSTER_K] {
    let mut counts = [0u32; CLUSTER_K];
    for it in items.iter().filter(|it| it.kind == ItemKind::Gold) {
        counts[region_of(it.pos, grid.width as i32, grid.height as i32)] += 1;
    }
    counts
}

/// Initial gold: region k gets `capacity × U(initial_fill)` pieces (≥ 1, limited by
/// free tiles), grown piece by piece so it clumps the same way regrowth does.
pub fn place_initial(
    cfg:     &RegrowthConfig,
    grid:    &Grid,
    blocked: &FxHashSet<GridPos>,
    rng:     &mut SmallRng,
) -> Vec<ItemState> {
    let (lo, hi) = (cfg.initial_fill.0.min(cfg.initial_fill.1), cfg.initial_fill.0.max(cfg.initial_fill.1));
    let mut items = Vec::new();
    for k in 0..CLUSTER_K {
        let fill = if hi > lo { rng.random_range(lo..hi) } else { lo };
        let target = ((cfg.capacity as f32 * fill).round() as u32).clamp(1, cfg.capacity.max(1));
        for _ in 0..target {
            if !place_in_region(k, &mut items, &[], grid, blocked, cfg.clump_bias, rng) {
                break;
            }
        }
    }
    items
}

/// One tick of logistic regrowth across all regions.
pub fn tick(
    cfg:     &RegrowthConfig,
    items:   &mut Vec<ItemState>,
    agents:  &[AgentState],
    grid:    &Grid,
    blocked: &FxHashSet<GridPos>,
    rng:     &mut SmallRng,
) {
    let counts = region_counts(items, grid);
    let capacity = cfg.capacity as f32;
    for (k, &s) in counts.iter().enumerate() {
        if s == 0 || s >= cfg.capacity {
            continue;
        }
        let s = s as f32;
        let p = (cfg.rate * s * (1.0 - s / capacity)).clamp(0.0, 1.0);
        if rng.random::<f32>() < p {
            place_in_region(k, items, agents, grid, blocked, cfg.clump_bias, rng);
        }
    }
}

/// Put one gold piece on a free tile of region `k`: next to existing gold in the region
/// with probability `clump_bias` (when there is such a tile), otherwise anywhere free in
/// the region. Tiles holding an item or an agent, walls, the base and `blocked` are
/// excluded. Returns false when the region has no free tile.
fn place_in_region(
    k:          usize,
    items:      &mut Vec<ItemState>,
    agents:     &[AgentState],
    grid:       &Grid,
    blocked:    &FxHashSet<GridPos>,
    clump_bias: f32,
    rng:        &mut SmallRng,
) -> bool {
    let (w, h) = (grid.width as i32, grid.height as i32);
    let occupied: FxHashSet<GridPos> =
        items.iter().map(|i| i.pos).chain(agents.iter().map(|a| a.pos)).collect();
    let gold_here: Vec<GridPos> = items.iter()
        .filter(|i| i.kind == ItemKind::Gold && region_of(i.pos, w, h) == k)
        .map(|i| i.pos)
        .collect();

    let mut free = Vec::new();
    let mut near = Vec::new();
    for (i, &tile) in grid.tiles().iter().enumerate() {
        let p = GridPos::new((i % grid.width) as i32, (i / grid.width) as i32);
        if tile != Tile::Free || region_of(p, w, h) != k || occupied.contains(&p) || blocked.contains(&p) {
            continue;
        }
        if gold_here.iter().any(|g| (g.x - p.x).abs().max((g.y - p.y).abs()) == 1) {
            near.push(p);
        }
        free.push(p);
    }
    if free.is_empty() {
        return false;
    }
    let pool = if !near.is_empty() && rng.random::<f32>() < clump_bias { &near } else { &free };
    let pos = pool[rng.random_range(0..pool.len())];
    items.push(ItemState { pos, kind: ItemKind::Gold });
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn cfg(capacity: u32, rate: f32) -> RegrowthConfig {
        RegrowthConfig { capacity, rate, initial_fill: (0.5, 0.9), clump_bias: 0.7 }
    }

    #[test]
    fn initial_placement_respects_capacity_and_blocked_tiles() {
        let grid = Grid::new(50, 50);
        let blocked: FxHashSet<GridPos> = (20..27).flat_map(|y| (20..27).map(move |x| GridPos::new(x, y))).collect();
        let mut rng = SmallRng::seed_from_u64(1);
        for _ in 0..50 {
            let c = cfg(12, 0.01);
            let items = place_initial(&c, &grid, &blocked, &mut rng);
            let counts = region_counts(&items, &grid);
            assert!(counts.iter().all(|&n| (1..=12).contains(&n)), "counts {counts:?}");
            assert!(items.iter().all(|i| !blocked.contains(&i.pos)));
            let unique: FxHashSet<GridPos> = items.iter().map(|i| i.pos).collect();
            assert_eq!(unique.len(), items.len(), "stacked gold");
        }
    }

    #[test]
    fn empty_regions_stay_empty_and_stock_never_exceeds_capacity() {
        let grid = Grid::new(50, 50);
        let blocked = FxHashSet::default();
        let mut rng = SmallRng::seed_from_u64(2);
        let c = cfg(10, 0.05); // fast growth, so saturation is reached
        let mut items = place_initial(&c, &grid, &blocked, &mut rng);
        // Strip region 4 completely.
        items.retain(|i| region_of(i.pos, 50, 50) != 4);
        for _ in 0..5_000 {
            tick(&c, &mut items, &[], &grid, &blocked, &mut rng);
            let counts = region_counts(&items, &grid);
            assert_eq!(counts[4], 0, "a stripped region regrew");
            assert!(counts.iter().all(|&n| n <= 10), "capacity exceeded: {counts:?}");
        }
        let counts = region_counts(&items, &grid);
        assert!(counts.iter().enumerate().all(|(k, &n)| k == 4 || n == 10), "did not saturate: {counts:?}");
    }

    #[test]
    fn growth_is_fastest_at_half_capacity() {
        // Expected new pieces over many ticks from a fixed stock (reset after each tick).
        let grid = Grid::new(50, 50);
        let blocked = FxHashSet::default();
        let c = RegrowthConfig { capacity: 20, rate: 0.02, initial_fill: (0.5, 0.5), clump_bias: 0.0 };
        let grown = |stock: usize| {
            let mut rng = SmallRng::seed_from_u64(3);
            let base: Vec<ItemState> = (0..stock).map(|i| ItemState { pos: GridPos::new(i as i32 % 16, i as i32 / 16), kind: ItemKind::Gold }).collect();
            let mut total = 0usize;
            for _ in 0..20_000 {
                let mut items = base.clone();
                tick(&c, &mut items, &[], &grid, &blocked, &mut rng);
                total += items.len() - stock;
            }
            total as f64 / 20_000.0
        };
        let (low, mid, high) = (grown(2), grown(10), grown(18));
        assert!(mid > low && mid > high, "growth low {low:.4} mid {mid:.4} high {high:.4}");
        // Logistic expectation for region 0: 0.02 · 10 · 0.5 = 0.1 per tick.
        assert!((mid - 0.1).abs() < 0.01, "mid-stock growth {mid:.4} vs expected 0.1");
    }
}
