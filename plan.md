# Plan — RL learning lab: v1 → v2 → v3

## Why this exists

This repo is for **learning RL by watching what choices do to agents**. The choices
under study are algorithms, network types (feed-forward, GRU, LSTM, Transformer),
action abstractions, observations, rewards, and training regimes. The testbeds are map
games that grow toward Battlefield-inspired team modes. Claude writes the code. The
user runs experiments, compares results and watches agents play.

Design priorities, in order:

1. **Switchable variants.** Every interesting choice is a config flag, so an experiment
   is "X vs Y over N seeds", not a code change.
2. **Experiment throughput.** Faster training means more seeds, and more seeds mean
   statistics you can trust.
3. **Visibility.** Learning curves with confidence intervals, behavior metrics, the
   Bevy viewer, replays.
4. **Own implementations where the libraries stop.** PyTorch and numpy in Python, Rust
   for the sim. SB3 stays as the tested reference: a new trainer must match it on v1
   before it is trusted.
5. **Interesting behavior.** Games with enough depth for memory, teamwork, roles,
   ambushes and objective play.

## Versions at a glance

| | v1 (done, closing out) | v2 (next) | v3 (after v2) |
|---|---|---|---|
| **Game** | Single agent, gold rush, static fully visible map | Single agent, **dynamic map with fog of war** | **Multiplayer**: 1v1 → 2v2 teams → CTF / Conquest / Rush |
| **Movement** | A* options | A* options (+ primitive-movement experiment flag) | A* options + tick-level tactics while enemies are visible |
| **New RL topics** | PPO, action masking, SMDP options (γ^k) | Partial observability, memory (GRU / LSTM / Transformer), non-stationary environments | Self-play, non-stationary opponents, cooperation, multi-agent credit assignment |
| **Trainer** | SB3 MaskablePPO + `SmdpMaskablePPO` rollout loop | Own trainer with switchable memory core | Own trainer + asynchronous multi-agent decisions + self-play |
| **Why this order** | — | Memory models can only be compared on a task that needs memory; almost all v1 code carries over | Adds only multi-agent problems once memory and the trainer already work |

Agents never learn path planning in the main line. That is a deliberate design choice;
primitive movement exists only as a one-off comparison experiment in v2.

---

## v1 — single-agent gold rush (status)

### What v1 is
- Rust sim (`sim/`): 50×50 map, random walls, gold clumps, speed and multiplier items,
  own base. The agent picks a high-level option (9 map regions, base, speed, multiplier,
  wait); A* walks there.
- Training (`rl/`): SB3 MaskablePPO with SMDP discounting, CNN over an egocentric crop +
  minimap + per-region features, stage 1–3 curriculum.
- Bevy viewer running the exported ONNX policy.

### Performance pass (2026-09-14)
Measured with `make bench` (laptop on AC, RTX 5090 Laptop 24 GB, Ryzen 9 9955HX3D):

| Config | Before | After | Speedup |
|---|---|---|---|
| Stage 1, 128 envs | 7,786 | 20,724 decisions/s | 2.7× |
| Stage 1, 512 envs | 8,088 | 24,185 decisions/s | 3.0× |
| Stage 3, 64 envs | 8,284 | 16,874 decisions/s | 2.0× |
| Pure Rust sim, 32 threads | 121k | 251k decisions/s | 2.1× |

- **Changes:** bf16 + channels_last CNN; batched and fused γ^k timeout bootstraps
  (`SmdpMaskablePPO`); GPU-side rollout observations; flat-array BFS and A*; faster
  item spawner; zero-copy Rust ↔ Python step into pinned buffers.
- **Proof of equivalence:** `./checker.bash equiv` — bit-exact sim fingerprints for
  both FFI paths, zero-copy env vs copy-based reference, `SmdpMaskablePPO` rollout vs
  stock MaskablePPO + SMDP callback. bf16 was A/B-tested separately (3 seeds, stage 1):
  train score 44.79 vs fp32 44.62, CI of the difference [+0.07, +0.31].
- **Where the time goes now:** the PPO update (50–60%). A sample costs ~5 µs per epoch
  at any minibatch size, so 4 epochs cap the loop near ~48k decisions/s. The remaining
  large speedups change learning (parallel rollout + update, fewer epochs, cheaper CNN,
  smaller observation) and are experiments, not free wins.

### Results of the 2026-09-14 stage-1 runs
Two runs, identical config (stage 1, 128 envs, 2M steps, unseeded — effectively two
seeds): `runs/run_s1_1789375928` (stopped at 1.74M) and `runs/run_s1_1789376744`.

| Steps | Score (mean) | Episode length (decisions) |
|---|---|---|
| 0 – 0.2M | 22 | 36 |
| 0.5 – 1.0M | 39 – 41 | 56 – 58 |
| 1.0 – 1.5M | 44 | 61 |
| last 10% | **45.1 – 45.2** (p10 38, p90 53) | 62 |

- **Reproducible:** both runs follow the same curve within ~1 point.
- **Saturated:** +1 point over the last 500k steps. Stage 1 is essentially solved for
  this policy and observation; more steps won't help.
- **Learned behavior (from telemetry):**
  - distance to the chosen gold: 19 → 6.2 tiles
  - option length: 28 → 16 ticks
  - skipping gold in its own region: 87% → 19%

  The agent learned to forage locally and bank often instead of crossing the map.
- **Training health:** explained variance 0.79, value loss down 50×, approx-KL
  0.012–0.022 (target 0.02), clip fraction 7–15%, entropy 1.95 → 0.32 (fairly
  deterministic at the end, as the entropy schedule intends). No red flags.
- **Throughput in the real `atb-train` loop:** 16.7–18.6k FPS (evals and logging
  included).
- **Weak spot — evaluation:** 10 eval episodes give std 20–58, so "eval_best" is picked
  largely by noise (three ONNX re-exports in the last minute of one run).
- **Open question:** is 45 good? There is no scripted baseline to compare against.

### v1 closeout (2026-09-14)
- [x] Commit the performance work (branch `v1-closeout`).
- [x] **Greedy baseline bot** (`sim/src/engine/greedy.rs`): same options and mask as the
  agent; banks when full or when the clock only allows the trip home, takes buffs no
  farther than the nearest gold, else nearest reachable gold.
- [x] **Evaluation:** `BatchedEvalCallback` — 64 fixed maps per eval (sampled + argmax +
  bot), eval_best selected by sampled game score; `make evaluate` for paired
  comparisons on 256+ maps.
- [x] **Seeds:** every run gets a concrete seed recorded in `run_info.json`.
- [x] **Learning fixes (A/B, stage 1, 3 seeds × 6 variants):** argmax play stalled on Wait
  (47% of decisions). Wait is now only legal when nothing else is, and γ = 0.995
  (beat 0.99 and 0.999). argmax score 43.7 → 46.6, argmax Wait 47% → 0%.
- [x] **Curriculum budgets:** 1.25M / 2M / 2M (was 1.75M / 2.5M / 3M), from the
  saturation points below.
- [ ] Tag `v1-final`.

**Final v1 results** — 3-seed curriculum with the new defaults, eval_best models scored
on the same 256 maps per stage as the greedy bot:

| Stage | Greedy bot | Agent, sampled | Agent, argmax | argmax vs bot | 98% of plateau reached |
|---|---|---|---|---|---|
| 1 | 47.5 | 45.5 ± 0.3 | 46.6 ± 0.2 | −0.9 (−2%) | 1.0–1.25M steps |
| 2 | 115.0 | 143.7 ± 0.9 | 145.9 ± 0.7 | **+30.9 (+27%)** | 1.0–2.0M |
| 3 | 165.5 | 212.2 ± 0.4 | 216.2 ± 0.8 | **+50.7 (+31%)** | 1.0–1.25M |

- Stage 1 (open map, gold only) is where greedy "nearest gold" is close to optimal; the
  agent matches it within 2%.
- With walls and speed/multiplier items (stages 2–3) the agent is ~30% better than the
  bot — the learned policy exploits trade-offs the hand-written rules don't.
- One full 3-stage curriculum takes ~9 minutes.

---

## v2 — single agent on a dynamic, partially visible map

### Goal
Create tasks where **remembering** and **adapting** pay off, so feed-forward, GRU, LSTM
and Transformer policies produce measurably different agents. Everything else stays as
close to v1 as possible, so differences can be attributed to the new mechanic or the
network.

### Dynamic mechanics (each a config flag, introduced in this order)

| # | Mechanic | What the agent must learn | What it tests |
|---|---|---|---|
| 1 | **Fog of war** (radius first, line of sight later) | Remember where gold was seen; scout unseen regions | Plain memory: FF vs GRU should separate clearly |
| 2 | **Shifting gold zones**: gold respawns mostly in one or two "rich" regions that move every N ticks | Track the currently rich area from recent pickups and sightings | Memory of hidden, changing state; non-stationarity |
| 3 | **Timed doors**: some wall segments open and close on a schedule | When to commit to a route (A* still paths through open doors) | Timing and periodic patterns; long context |
| 4 | **Moving hazards** on predictable patrol paths (cost score/time on contact) | Avoid by timing rather than pathing | Pattern memory; option interrupts |

**First milestone uses 1 + 2 together:** fog alone is learnable by scouting; the moving
rich zone forces the agent to keep and update a belief.

**Fog details:**
- Crop, minimap and per-region features show only what is visible now.
- Optional "last seen" channel (age of the information): with it, the environment does
  part of the memory work; without it, the network must. That on/off switch is itself
  a clean experiment.
- Action masks must not leak hidden information (a region's action cannot become
  invalid just because hidden gold vanished).

### Observations v2
- Egocentric crop with terrain / item / fog channels only. **No broadcast scalar
  channels** (43% of v1's 8,692 floats were copied scalars; also cuts the host→GPU copy).
- Scalar vector: carried gold, buffs, time left, score, current option.
- Fog-aware minimap and per-region features.
- Entity list (fixed max, masked) for attention encoders: visible items, base, doors,
  hazards.
- Obs build cost tracked; one BFS per decision shared by obs, masks and goal resolution.

### Trainer v2 (own, PyTorch)
Needed because SB3 cannot combine action masking with recurrence, and has no GRU or
Transformer policies.

Policy = **encoder × core × heads**, each chosen by config:

| Part | Variants |
|---|---|
| Encoder | MLP, CNN (crop + minimap), entity attention, combos |
| Core | none (feed-forward), GRU, LSTM, Transformer (causal, over the last N decisions) |
| Heads | masked action logits, value; optional auxiliary prediction heads |

- **PPO** with SMDP GAE (γ^k), clipping, KL stop, value clipping, advantage normalization
  as flags; bf16; GPU minibatches.
- **Recurrent PPO:** hidden states stored at decision time; fixed-length sequence chunks
  with optional burn-in; resets at episode end; padding masks.
- **Transformer core:** context of the last N decisions; KV cache during rollout, full
  sequences in training; optional GTrXL-style gating.
- **Parity first:** on v1 gold rush (no fog, feed-forward core) it must match SB3's
  results over 5 seeds before any v2 experiment counts.
- **Primitive-movement flag:** actions move/wait every tick instead of A* options, for
  the one-off "options vs primitives" comparison.

### v2 milestones
Each item is checked off only after it builds, tests pass and the acceptance criterion
is verified.

- **V2.1 — Experiment runner + statistics**
  - [ ] Run directories with seed, config, git hash and power state; sweep runner
    (config grid × seeds); report generator (IQM, bootstrap CIs, probability of
    improvement).
  - [ ] First report on v1: SMDP γ^k vs plain γ, 5 seeds each.
  - **Accept:** one command produces a comparison report.
- **V2.2 — Own trainer, feed-forward, v1 parity**
  - [ ] Encoder (MLP, CNN) × core (none) × heads; PPO + SMDP GAE.
  - [ ] GAE and PPO loss correctness tests against naive references; learning smoke test.
  - **Accept:** matches SB3 on stages 1–3 within 95% CI over 5 seeds; throughput ≥ current.
- **V2.3 — Observations v2 + fog + shifting gold zones**
  - [ ] New obs layout; radius fog; last-seen channel flag; shifting rich zones; mask
    leak test.
  - [ ] Greedy baseline bot updated for fog (scouts, then forages).
  - [ ] Viewer shows fog and the rich zone.
  - **Accept:** without fog, performance not worse than V2.2 (CI); with fog, the
    feed-forward agent still beats random.
- **V2.4 — Recurrent cores (GRU, LSTM)**
  - [ ] Recurrent PPO; memory toy task (cue shown then hidden) solved by GRU/LSTM and
    not by feed-forward; ONNX export with state I/O; viewer support.
  - **Accept:** report — FF vs GRU vs LSTM × fog on/off × last-seen channel on/off,
    5 seeds each.
- **V2.5 — Transformer core + entity attention**
  - [ ] Causal Transformer with KV cache; entity-attention encoder; KV-cache equivalence
    test; cost benchmark per core.
  - **Accept:** report — FF vs GRU vs LSTM vs Transformer (score, sample efficiency,
    wall-clock).
- **V2.6 — More dynamics + primitive movement**
  - [ ] Timed doors; moving hazards; line-of-sight fog.
  - [ ] Primitive-movement flag.
  - **Accept:** report per mechanic with the best two cores; options vs primitives
    report.

### v2 experiment ladder
Each rung is a report with ≥ 5 seeds per variant.
1. **Discounting:** SMDP γ^k vs plain γ; γ = 0.95 / 0.99 / 0.999.
2. **GAE λ:** 0 / 0.9 / 0.95 / 1 — the bias–variance trade-off on real curves.
3. **PPO internals:** clip range, epochs, minibatch size, value clipping, advantage
   normalization, KL stop.
4. **Throughput vs learning:** parallel rollout + update (one-update-stale data) vs
   standard; n_envs 128 → 4k at a fixed sample budget.
5. **Encoders:** MLP vs CNN vs entity attention.
6. **Memory:** FF vs GRU vs LSTM vs Transformer, fog on/off, last-seen channel on/off,
   context length, burn-in.
7. **Non-stationarity:** how fast rich zones move vs how quickly each core adapts.
8. **Action abstraction:** options vs primitive movement.
9. **Reward design:** shaped vs sparse.

---

## v3 — multiplayer and teams

### Goal
Agents compete and cooperate. New topics: self-play, opponents that learn too,
cooperation, credit assignment across teammates, asymmetric roles.

### Order of games

| Step | Game | Why at this point |
|---|---|---|
| 3.1 | **1v1 gold race** on the v2 map (no combat) | Smallest multi-agent change: shared resources, self-play, asynchronous decisions |
| 3.2 | **2v2 gold race + combat**: death drops carried gold, respawn at base | Teams, stealing, escorting; still the familiar gold economy |
| 3.3 | **Team Deathmatch** | Pure combat: focus fire, positioning, trading |
| 3.4 | **Capture the Flag** | Roles (attacker / escort / defender), sparse reward |
| 3.5 | **Conquest** | Holding control points, spreading vs grouping, long-horizon credit |
| 3.6 | **Rush** | Asymmetric attackers vs defenders |

### Multi-agent engine
- `SimCore` generalizes from `agents[0]` to N agents in T teams; per-agent committed
  goals, nav cache, event anchors, option accumulators, obs buffer.
- **Asynchronous options:** the env ticks until at least one learning agent needs a
  decision; output carries a `needs_decision` mask; only those agents act, the others
  continue their options.
- **Option interrupts:** enemy spotted, took damage, objective state changed.
- **Game modes as a Rust trait:**

```rust
trait GameMode {
    fn reset(&mut self, world: &mut World, rng: &mut SmallRng);
    fn tick(&mut self, world: &mut World) -> ModeEvents;   // scoring, objectives, tickets
    fn rewards(&self, events: &ModeEvents, out: &mut [RewardBreakdown]);
    fn outcome(&self, world: &World) -> Option<Outcome>;  // win / loss / draw
    fn options(&self) -> &[OptionKind];                    // mode-specific option set
    fn obs_extra(&self, world: &World, agent: AgentId, out: &mut [f32]);
}
```

- **Shared mechanics:** HP and damage, attack range with line of sight and cooldown,
  respawn waves, optional encumbrance, team-relative observations (one shared policy
  can play either side).
- **Action modes:** `options` (decide at option boundaries) and `hybrid` (options plus
  tick-level tactics — attack, hold, retreat — while an enemy is visible).

### Opponents and training
- **Scripted bots** per mode (baselines, curriculum, sanity checks), reusing ideas from
  `algorithm/behavior/goap.rs` and the removed combat code (`1e4f6a8`, `97ef380`).
- **Self-play:** snapshot pool; opponent sampling latest / uniform / prioritized by win
  rate; Elo / Bradley–Terry ratings; round-robin tournaments; non-transitivity checks.
- **Trainer additions:** SMDP GAE over asynchronous per-agent decision streams;
  parameter sharing with agent/role embedding; team-shared vs individual reward;
  decentralized vs centralized critic.
- **Behavior metrics:** distance to teammates, role specialization (divergence between
  teammates' option distributions), gold stolen, kills while carrying, flag returns,
  time on points.
- **Replays:** compact per-tick state recorded in training and tournaments, played back
  in the Bevy viewer.

### v3 milestones
- **V3.1 — Multi-agent engine + 1v1 gold race**
  - [ ] N-agent `SimCore`; `needs_decision` stepping; gold rush ported onto `GameMode`
    (bit-exact parity with single-agent gold rush).
  - [ ] Async decision-stream buffer + naive-loop GAE reference test.
  - [ ] Self-play pool, Elo, tournament script; replay recording.
  - **Accept:** agent beats the greedy bot > 80%; Elo rises against the snapshot pool.
- **V3.2 — 2v2 with combat**
  - [ ] Combat, death drop, respawn, team-relative obs; hybrid action mode; scripted
    team bot; viewer teams/HP.
  - **Accept:** beats the bot team > 80%; report — team-shared vs individual reward.
- **V3.3 – V3.6 — TDM, CTF, Conquest, Rush**
  - [ ] One mode at a time, each with rules tests, scripted bot, behavior metrics.
  - **Accept per mode:** beats its bot; at least one architecture or training-regime report.
- **V3.7 — Algorithm ladder (open-ended)**
  - [ ] Centralized critic vs decentralized; IMPALA-style actor-learner with V-trace;
    DQN on options; population-based training.

### v3 experiment ladder
1. **Self-play regime:** latest vs uniform pool vs prioritized pool — strategy cycling,
   non-transitivity.
2. **Reward:** team-shared vs individual; sparse win/loss vs shaped.
3. **Critic:** decentralized vs centralized.
4. **Memory under opponents:** best v2 cores vs feed-forward when the other agents are
   the hidden state.
5. **Asymmetry (Rush):** one net with a role flag vs two nets.
6. **Algorithms:** PPO vs IMPALA/V-trace vs DQN on the same mode.

---

## Shared foundations (all versions)

### Why the sim stays on the CPU
- Game rules get branch-heavy (fog, doors, flags, capture zones, tickets) — natural in
  Rust, painful as branch-free GPU tensor code.
- A* options stay as they are.
- The sim is no longer the bottleneck: 251k decisions/s vs a training loop capped near
  ~48k by the PPO update.
- A GPU tensor sim is worth revisiting only for an experiment needing millions of steps/s
  with tiny networks and tick-level actions.

### Testing strategy
- **Rust:** unit tests per rule; invariants (gold / flag / ticket conservation, no agent
  in walls, HP bounds, option accumulators match per-tick recomputation); seeded
  determinism; bit-exact parity when a refactor must not change behavior.
- **Equivalence guards (exist):** `./checker.bash equiv` — sim fingerprints for both FFI
  paths, env wrapper, rollout loop. Extended whenever performance work touches a path.
- **Python:** FFI contract tests; GAE / PPO loss vs naive references; recurrent chunking
  alignment; KV-cache equivalence; learning smoke tests including the memory toy task.
- **Benchmarks:** `make bench` (per-phase breakdown); pure-Rust sim bench; every result
  stamped with power profile and AC state.

### Visualization
- Bevy viewer grows with each version: fog and rich zones (v2), teams / HP / objectives
  (v3), policy overlays (action probabilities, value, chosen option, attention).
- ONNX export gains hidden-state inputs/outputs for recurrent cores.

## Risks and open questions

- **Evaluation noise hides real differences.** Mitigation: batched, seeded evaluation
  with many episodes (v1 closeout) before any v2 report.
- **Memory-model bugs look like "memory doesn't help".** Mitigation: the memory toy task
  must pass first.
- **Fog leaking through masks or features** makes memory unnecessary. Mitigation: a leak
  test that changes hidden state and checks the observation and mask stay identical.
- **Async multi-agent buffers are the trickiest code (v3).** Mitigation: naive-loop
  reference test before any training run on them.
- **Sequence models may cap throughput well below the sim.** Measured at V2.4 / V2.5.
- **Laptop thermals and power state distort comparisons.** Runs log power profile, AC
  state and temperatures; reports flag mixed states.
- **Scope creep across v3 modes.** Modes land one at a time, each only after its
  predecessor has a bot, tests and a report.
- **Open:**
  - Fog radius and rich-zone shift interval defaults (tune so FF clearly degrades but
    the task stays learnable).
  - Map and team sizes per v3 mode.
  - When to delete the SB3 path (after V2.2 parity, or keep permanently as reference).
