// src/engine/nav.rs
//
// Low-level navigation for the RL agent: A* to a goal tile with a per-agent path
// cache. The policy chooses high-level goals (a gold region, the base, a buff
// item); this module is the A* "controller" that walks there one step at a time.
//
// (Previously this lived in engine/enemy.rs alongside scripted-enemy AI; combat
// was removed for the single-agent gold rush, so only the navigation half remains.)

use std::cell::RefCell;
use std::collections::{BinaryHeap, VecDeque};
use std::cmp::Reverse;

use crate::entity::agent::{AgentState, Action, Dir};
use crate::world::coords::GridPos;
use crate::world::grid::Grid;

// ── Search scratch ─────────────────────────────────────────────────────────────
//
// BFS and A* run once or more per decision on every Rayon thread, so they work on a
// per-thread scratch instead of allocating: a walkability mask padded with a
// one-tile non-walkable border (neighbor lookups need no bounds checks), a flat
// queue, and flat g-score / back-pointer arrays indexed by tile (instead of hash
// maps keyed by GridPos). Search order and tie-breaking are unchanged, so results
// are identical to the reference implementations kept in the tests below.

type OpenEntry = (Reverse<i32>, Reverse<i32>, i32, GridPos);

#[derive(Default)]
struct Scratch {
    walk:  Vec<bool>,   // (w+2) × (h+2), padded border = false
    queue: Vec<u32>,    // BFS queue of padded indices
    g:     Vec<i32>,    // A* g-score per tile (row-major w × h)
    came:  Vec<u32>,    // A* back-pointer per tile (row-major index, u32::MAX = none)
    open:  BinaryHeap<OpenEntry>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

const NO_PARENT: u32 = u32::MAX;

/// Fill `walk` with the padded walkability mask of `grid`; returns the padded width.
fn fill_padded_walk(grid: &Grid, walk: &mut Vec<bool>) -> usize {
    let (w, h) = (grid.width, grid.height);
    let pw = w + 2;
    walk.clear();
    walk.resize(pw * (h + 2), false);
    for (row, tiles) in grid.tiles().chunks_exact(w).enumerate() {
        let start = (row + 1) * pw + 1;
        for (dst, t) in walk[start..start + w].iter_mut().zip(tiles) {
            *dst = t.is_walkable();
        }
    }
    pw
}

/// Legal move from padded index `pi` by (dx, dy): target walkable, and a diagonal
/// additionally needs both adjacent cardinals clear (same rule as `diagonal_clear`).
#[inline(always)]
fn padded_step_ok(walk: &[bool], pw: usize, pi: usize, dx: i32, dy: i32) -> Option<usize> {
    let ni = (pi as isize + dy as isize * pw as isize + dx as isize) as usize;
    if !walk[ni] {
        return None;
    }
    if dx != 0 && dy != 0
        && !(walk[(pi as isize + dx as isize) as usize]
            && walk[(pi as isize + dy as isize * pw as isize) as usize])
    {
        return None;
    }
    Some(ni)
}

// Chebyshev distance — admissible heuristic for 8-directional movement where a
// diagonal step costs the same as a cardinal step.
fn chebyshev(a: GridPos, b: GridPos) -> i32 {
    (a.x - b.x).abs().max((a.y - b.y).abs())
}

// All 8 movement directions: (dx, dy, Dir).
const DIRS: [(i32, i32, Dir); 8] = [
    ( 0,  1, Dir::N),
    ( 0, -1, Dir::S),
    ( 1,  0, Dir::E),
    (-1,  0, Dir::W),
    ( 1,  1, Dir::NE),
    (-1,  1, Dir::NW),
    ( 1, -1, Dir::SE),
    (-1, -1, Dir::SW),
];

fn astar(grid: &Grid, start: GridPos, goal: GridPos) -> VecDeque<GridPos> {
    if start == goal {
        return VecDeque::new();
    }

    // Tie-break toward the straight start→goal line. `deviation` is the magnitude of
    // the cross product of the start→goal vector with the goal→node vector — i.e. how
    // far the node sits off that line. Breaking equal-f ties by it (smallest first)
    // keeps the path straight instead of hooking to one side, the artifact you get
    // from plain lexicographic ordering.
    let (sdx, sdy) = (start.x - goal.x, start.y - goal.y);
    let deviation = |n: GridPos| ((n.x - goal.x) * sdy - sdx * (n.y - goal.y)).abs();

    SCRATCH.with_borrow_mut(|s| {
        let w = grid.width;
        let pw = fill_padded_walk(grid, &mut s.walk);
        let n_tiles = w * grid.height;
        s.g.clear();
        s.g.resize(n_tiles, i32::MAX);
        s.came.clear();
        s.came.resize(n_tiles, NO_PARENT);
        let tile = |p: GridPos| p.y as usize * w + p.x as usize;
        let padded = |p: GridPos| (p.y as usize + 1) * pw + p.x as usize + 1;

        // Open set ordered by (f-score, deviation) ascending — Reverse flips Rust's
        // max-heap so the cheapest node pops first. f = g + heuristic estimate to goal.
        // Each entry also carries its g so we can skip stale duplicates a node left in
        // the heap from before a cheaper route to it was found. The tuple is totally
        // ordered, so pop order does not depend on push order.
        let open = &mut s.open;
        open.clear();
        s.g[tile(start)] = 0;
        open.push((Reverse(chebyshev(start, goal)), Reverse(deviation(start)), 0, start));

        while let Some((_, _, g, current)) = open.pop() {
            if current == goal {
                // Follow the back-pointers from goal to start, yielding the start→goal
                // path with start excluded (the agent already stands there).
                let mut path = VecDeque::new();
                let mut cur = goal;
                while cur != start {
                    path.push_front(cur);
                    match s.came[tile(cur)] {
                        NO_PARENT => break,
                        prev => cur = GridPos::new((prev as usize % w) as i32, (prev as usize / w) as i32),
                    }
                }
                return path;
            }
            let ci = tile(current);
            if g > s.g[ci] {
                continue; // a cheaper route to `current` was already expanded
            }
            let cpi = padded(current);
            for &(dx, dy, _) in &DIRS {
                if padded_step_ok(&s.walk, pw, cpi, dx, dy).is_none() {
                    continue;
                }
                let neighbor = GridPos::new(current.x + dx, current.y + dy);
                let ni = tile(neighbor);
                let tentative_g = g + 1;
                if tentative_g < s.g[ni] {
                    s.g[ni] = tentative_g;
                    s.came[ni] = ci as u32;
                    let f = tentative_g + chebyshev(neighbor, goal);
                    open.push((Reverse(f), Reverse(deviation(neighbor)), tentative_g, neighbor));
                }
            }
        }
        VecDeque::new() // no path found
    })
}

/// Breadth-first true-movement distance from `start` to every walkable tile, using
/// the agent's own 8-connected movement (diagonals require both adjacent cardinals
/// clear, matching `astar`). Returns a row-major `width × height` buffer of step
/// counts; unreachable tiles (and the start tile if blocked) are `-1`.
///
/// Movement cost is uniform 1 per step (a diagonal costs the same as a cardinal),
/// so a plain BFS gives exact shortest path lengths. This is the "path-aware"
/// distance the policy sees in its cluster features — unlike Chebyshev it accounts
/// for walls, so a region that is near in straight-line but walled off reads as far.
pub fn dist_field(grid: &Grid, start: GridPos) -> Vec<i32> {
    let mut dist = Vec::new();
    dist_field_into(grid, start, &mut dist);
    dist
}

/// `dist_field` writing into a caller-owned buffer (resized to `width × height`), so
/// the per-decision observation build reuses one allocation.
pub fn dist_field_into(grid: &Grid, start: GridPos, dist: &mut Vec<i32>) {
    let (w, h) = (grid.width, grid.height);
    dist.clear();
    dist.resize(w * h, -1);
    if !grid.is_walkable(start.x, start.y) {
        return;
    }
    SCRATCH.with_borrow_mut(|s| {
        let pw = fill_padded_walk(grid, &mut s.walk);
        let q = &mut s.queue;
        q.clear();
        dist[start.y as usize * w + start.x as usize] = 0;
        q.push(((start.y as usize + 1) * pw + start.x as usize + 1) as u32);
        let mut head = 0;
        while head < q.len() {
            let pi = q[head] as usize;
            head += 1;
            // Padded → row-major tile index: the border adds one row and one column.
            let (px, py) = (pi % pw, pi / pw);
            let d = dist[(py - 1) * w + (px - 1)];
            for &(dx, dy, _) in &DIRS {
                let Some(ni) = padded_step_ok(&s.walk, pw, pi, dx, dy) else { continue };
                let oi = (py as isize - 1 + dy as isize) as usize * w
                    + (px as isize - 1 + dx as isize) as usize;
                if dist[oi] == -1 {
                    dist[oi] = d + 1;
                    q.push(ni as u32);
                }
            }
        }
    });
}

/// Path distance (from a `dist_field`) to `p`, or `None` if `p` is OOB/unreachable.
#[inline]
pub fn dist_at(dist: &[i32], grid: &Grid, p: GridPos) -> Option<i32> {
    if !grid.in_bounds(p.x, p.y) {
        return None;
    }
    let d = dist[p.y as usize * grid.width + p.x as usize];
    if d < 0 { None } else { Some(d) }
}

fn path_next_dir(current: GridPos, path: &VecDeque<GridPos>) -> Option<Dir> {
    let next = path.front()?;
    let dx = next.x - current.x;
    let dy = next.y - current.y;
    DIRS.iter().find(|&&(ex, ey, _)| ex == dx && ey == dy).map(|&(_, _, d)| d)
}

// ── Path cache ──────────────────────────────────────────────────────────────────

/// Per-agent A* path cache. Recomputes only when the goal changes or the path is
/// consumed.
#[derive(Default)]
pub struct NavCache {
    path:        VecDeque<GridPos>,
    cached_goal: Option<GridPos>,
}

impl NavCache {
    pub fn new() -> Self { Self::default() }
    pub fn path(&self) -> &VecDeque<GridPos> { &self.path }
}

/// Navigate one step toward `target` using cached A*.
pub fn navigate_action(
    agent:   &AgentState,
    target:  GridPos,
    grid:    &Grid,
    cache:   &mut NavCache,
) -> Action {
    // Pop stale front nodes (agent already there after a multi-tile move).
    while cache.path.front() == Some(&agent.pos) {
        cache.path.pop_front();
    }

    // Recompute A* when the goal changed, the path is exhausted, OR the agent has
    // drifted off the cached path. The drift case matters: a 2-tile speed move can
    // overshoot a turn in the path and land the agent on a tile the next waypoint
    // is no longer adjacent to. Without this check `path_next_dir` returns None →
    // Wait, but the goal (nearest gold) is unchanged so the cache never refreshes —
    // the agent freezes mid-map, re-selecting the same nav goal forever (the
    // "valid A* path but agent never moves" bug).
    let off_path = cache.path.front()
        .is_some_and(|&n| chebyshev(agent.pos, n) != 1);
    if cache.cached_goal != Some(target) || cache.path.is_empty() || off_path {
        cache.path        = astar(grid, agent.pos, target);
        cache.cached_goal = Some(target);
        while cache.path.front() == Some(&agent.pos) {
            cache.path.pop_front();
        }
    }

    match path_next_dir(agent.pos, &cache.path) {
        Some(dir) => { cache.path.pop_front(); Action::Move(dir) }
        None      => Action::Wait,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::tile::Tile;
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};
    use std::collections::HashMap;

    // ── Reference implementations ─────────────────────────────────────────────
    // The original, allocation-heavy BFS and A* (hash maps keyed by GridPos, bounds-
    // checked neighbor iteration). The optimized versions above must match them
    // exactly on random maps — same distances, same paths (tie-breaks included).

    fn ref_walkable(grid: &Grid, x: i32, y: i32) -> bool {
        grid.get(x, y).is_some_and(|t| t.is_walkable())
    }

    fn ref_neighbors(grid: &Grid, from: GridPos) -> impl Iterator<Item = GridPos> + '_ {
        DIRS.iter().filter_map(move |&(dx, dy, _)| {
            if dx != 0 && dy != 0
                && !(ref_walkable(grid, from.x + dx, from.y) && ref_walkable(grid, from.x, from.y + dy))
            {
                return None;
            }
            let (nx, ny) = (from.x + dx, from.y + dy);
            ref_walkable(grid, nx, ny).then(|| GridPos::new(nx, ny))
        })
    }

    fn ref_dist_field(grid: &Grid, start: GridPos) -> Vec<i32> {
        let mut dist = vec![-1i32; grid.width * grid.height];
        if !ref_walkable(grid, start.x, start.y) {
            return dist;
        }
        let idx = |p: GridPos| p.y as usize * grid.width + p.x as usize;
        let mut q = VecDeque::new();
        dist[idx(start)] = 0;
        q.push_back(start);
        while let Some(c) = q.pop_front() {
            let d = dist[idx(c)];
            for n in ref_neighbors(grid, c) {
                if dist[idx(n)] == -1 {
                    dist[idx(n)] = d + 1;
                    q.push_back(n);
                }
            }
        }
        dist
    }

    fn ref_astar(grid: &Grid, start: GridPos, goal: GridPos) -> VecDeque<GridPos> {
        if start == goal {
            return VecDeque::new();
        }
        let (sdx, sdy) = (start.x - goal.x, start.y - goal.y);
        let deviation = |n: GridPos| ((n.x - goal.x) * sdy - sdx * (n.y - goal.y)).abs();
        let mut open = BinaryHeap::new();
        let mut came_from: HashMap<GridPos, GridPos> = HashMap::new();
        let mut g_score: HashMap<GridPos, i32> = HashMap::new();
        g_score.insert(start, 0);
        open.push((Reverse(chebyshev(start, goal)), Reverse(deviation(start)), 0, start));
        while let Some((_, _, g, current)) = open.pop() {
            if current == goal {
                let mut path = VecDeque::new();
                let mut cur = goal;
                while cur != start {
                    path.push_front(cur);
                    match came_from.get(&cur) {
                        Some(&prev) => cur = prev,
                        None => break,
                    }
                }
                return path;
            }
            if g > g_score[&current] {
                continue;
            }
            for neighbor in ref_neighbors(grid, current) {
                let tentative_g = g + 1;
                if tentative_g < *g_score.get(&neighbor).unwrap_or(&i32::MAX) {
                    g_score.insert(neighbor, tentative_g);
                    came_from.insert(neighbor, current);
                    let f = tentative_g + chebyshev(neighbor, goal);
                    open.push((Reverse(f), Reverse(deviation(neighbor)), tentative_g, neighbor));
                }
            }
        }
        VecDeque::new()
    }

    fn random_grid(rng: &mut SmallRng, w: usize, h: usize, density: f64) -> Grid {
        let mut grid = Grid::new(w, h);
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                if rng.random_bool(density) {
                    grid.set(x, y, Tile::Obstacle);
                }
            }
        }
        grid
    }

    #[test]
    fn optimized_bfs_and_astar_match_reference_on_random_maps() {
        let mut rng = SmallRng::seed_from_u64(0xA57A);
        let mut reused = Vec::new();
        for case in 0..400 {
            let (w, h) = (rng.random_range(1..60usize), rng.random_range(1..60usize));
            let grid = random_grid(&mut rng, w, h, [0.0, 0.15, 0.3, 0.45][case % 4]);
            for _ in 0..6 {
                let a = GridPos::new(rng.random_range(0..w as i32), rng.random_range(0..h as i32));
                let b = GridPos::new(rng.random_range(0..w as i32), rng.random_range(0..h as i32));
                assert_eq!(dist_field(&grid, a), ref_dist_field(&grid, a), "BFS mismatch case {case}");
                dist_field_into(&grid, a, &mut reused);
                assert_eq!(reused, ref_dist_field(&grid, a), "BFS (reused buffer) mismatch case {case}");
                assert_eq!(astar(&grid, a, b), ref_astar(&grid, a, b), "A* mismatch case {case} {a:?}->{b:?}");
            }
        }
    }

    fn agent_at(pos: GridPos) -> AgentState {
        AgentState {
            pos,
            gold_carried: 0,
            score:        0,
            speed_buff:   0,
            move_energy:  0,
            mult_charge:  0,
            spawn_pos:    pos,
            base_pos:     pos,
            team:         0,
            hearts:       1,
            ammo:         0,
        }
    }

    /// Replicate engine::physics movement for `moves` tiles in one direction,
    /// stopping at walls or on the navigation target `stop_at` (mirrors
    /// physics::apply_move, which halts on the goal so it never overshoots it).
    fn step_move(agent: &mut AgentState, grid: &Grid, dir: Dir, moves: u32, stop_at: GridPos) {
        let (dx, dy) = dir.delta();
        for _ in 0..moves {
            if agent.pos == stop_at { break; }
            let next = agent.pos.apply_delta(dx, dy);
            if !grid.is_walkable(next.x, next.y) { break; }
            agent.pos = next;
            if next == stop_at { break; }
        }
    }

    /// Regression for the "valid A* path but the agent never moves" freeze.
    ///
    /// A 2-tile speed move can overshoot a turn in the cached path, leaving the
    /// agent on a tile the next waypoint is no longer adjacent to. The cache used
    /// to recompute ONLY on a goal change or an empty path, so with the goal
    /// unchanged the stale, non-adjacent path persisted: `path_next_dir` returned
    /// None → Wait, the agent didn't move, the goal stayed identical, and it froze
    /// forever. navigate_action must instead detect the divergence and recompute.
    #[test]
    fn diverged_cached_path_recomputes_instead_of_freezing() {
        let grid  = Grid::new(12, 12); // all walkable
        let agent = agent_at(GridPos::new(5, 5));
        let goal  = GridPos::new(9, 5);

        // Seed the cache as if a previous multi-tile move overshot a turn: the
        // front waypoint (5,7) is two tiles from the agent (Chebyshev 2), so it is
        // NOT a legal single step — the exact frozen state.
        let mut cache = NavCache::new();
        cache.path = VecDeque::from(vec![
            GridPos::new(5, 7), GridPos::new(7, 6), goal,
        ]);
        cache.cached_goal = Some(goal);

        let act = navigate_action(&agent, goal, &grid, &mut cache);

        // Pre-fix this returned Action::Wait (frozen). It must now recompute and
        // step toward the goal (eastward, the +x direction).
        match act {
            Action::Move(dir) => {
                let (dx, _) = dir.delta();
                assert!(dx > 0, "expected an eastward step toward the goal, got {dir:?}");
            }
            Action::Wait => panic!("navigate_action froze on a diverged cached path"),
        }
    }

    /// End-to-end navigation-robustness stress test: even if the caller advances the
    /// agent two tiles per step (overshooting turns in the cached path), navigate_action
    /// must re-sync and still reach the goal — never a permanent stall. The live sim now
    /// caps movement at one tile/tick (the move-energy cadence), so this is a defensive
    /// guard rather than the speed-buff path it originally modelled.
    #[test]
    fn overshooting_navigation_reaches_goal() {
        let grid  = Grid::new(20, 20);
        let mut agent = agent_at(GridPos::new(1, 1));
        let goal  = GridPos::new(17, 12); // off-axis → the path turns
        let mut cache = NavCache::new();

        let mut ticks = 0;
        while agent.pos != goal && ticks < 500 {
            match navigate_action(&agent, goal, &grid, &mut cache) {
                Action::Move(dir) => step_move(&mut agent, &grid, dir, 2, goal), // 2-tile overshoot stress
                Action::Wait      => {}
            }
            ticks += 1;
        }
        assert_eq!(agent.pos, goal, "agent failed to reach goal within {ticks} ticks (frozen?)");
    }

    /// Sanity: ordinary single-tile navigation around an obstacle still arrives.
    #[test]
    fn single_step_navigation_reaches_goal_around_obstacle() {
        let mut grid = Grid::new(12, 12);
        // A vertical wall with a gap, forcing the path to turn.
        for y in 0..10 {
            grid.set(6, y, Tile::Obstacle);
        }
        let mut agent = agent_at(GridPos::new(2, 2));
        let goal  = GridPos::new(10, 2);
        let mut cache = NavCache::new();

        let mut ticks = 0;
        while agent.pos != goal && ticks < 500 {
            match navigate_action(&agent, goal, &grid, &mut cache) {
                Action::Move(dir) => step_move(&mut agent, &grid, dir, 1, goal),
                Action::Wait      => break,
            }
            ticks += 1;
        }
        assert_eq!(agent.pos, goal, "agent failed to reach goal around the wall");
    }
}
