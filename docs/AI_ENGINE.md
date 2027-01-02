# How the GD AI engine works

This document describes the behaviour implemented in the source. It is intended for players, testers, and contributors who want to understand what the AI actually does rather than only read a feature list.

## 1. The attempt loop

A learning attempt follows this cycle:

1. **Observe** the nearby gameplay geometry and the player's current control mode/state.
2. **Choose** whether to replay a saved input, reuse a proven memory, consult fuzzy memory/neural policy, or deliberately explore a new input.
3. **Apply** a mode-tagged button state, including explicit release gaps and short release periods after portals.
4. **Measure** progress, movement, target distance, and whether the attempt diverged from an accepted replay trace.
5. **Remember** safe observations with an evidence level, then queue training work for small per-frame slices.
6. **Search** for a better route by changing a relevant timing/hold, inserting a pulse/release gap, or testing removal of a potentially unnecessary jump.

The saved path is the accepted baseline. A candidate is temporary until it is validated by an attempt that improves progress or completes the level.

## 2. Perception and state representation

`Sight` stores a compact binary description of the current situation:

- A **12-column by 7-row forward grid**. Each cell has ten object channels.
- Gameplay channels distinguish solid geometry, hazards, pads, rings/orbs, dash rings, portals, and additional recognized object classes.
- Player-state channels include grounded/airborne/flying context.
- One-hot movement mode: cube, ship, ball, UFO, wave, robot, spider, or swing.
- One of four vertical-velocity bands.
- Runtime world position and vertical velocity used by target prediction and landing observation. These continuous coordinates are not part of the neural memory key.

The mod uses a forward observation window from the current player to nearby level objects. It intentionally ignores decoration when building the learning state. Object recognition is based on the object classes currently handled by `main.cpp`; custom mechanics the mod does not recognize cannot be reasoned about reliably.

## 3. Decision order

At each decision point the control system uses the following order:

1. **Recorded route/candidate replay.** While inside a known route, the AI replays the saved mode-tagged schedule. A missing press means release; the system does not silently replace a recorded neutral gap with a fresh neural decision.
2. **Exact proven memory.** An exact state with a confirmed lesson is followed with very low exploration.
3. **Fuzzy cross-level recall.** When enabled, the engine examines a bounded set of nearby memories in the same movement/state context and compares their geometry. High-confidence transfer requires confirmed evidence. Failed-run observations alone cannot force a fuzzy action.
4. **Neural policy.** A compact 32-hidden-unit network estimates the probability of pressing. It is used for states that do not have a decisive proven recall.
5. **Visual flight guidance.** Ship and wave can use a six-column lookahead planner. It scores hazards/solid geometry, adds a clearance penalty, and uses dynamic programming to find a lower-risk reachable row path. The first path step supplies the vertical-control hint.
6. **Exploration.** New and uncertain states are tested. Exact proven recall and high-confidence fuzzy recall reduce random overrides; ship/wave visual hints are not randomly reversed on the same control tick.
7. **Mode-specific hold/release safety.** Unexplored holds are bounded. Different modes use different maximum holds and release intervals, and input is briefly released after a mode portal.

Decision cadence adapts to target distance. Safe sections use fewer policy decisions; cube/robot-like modes tighten to one-tick decisions near a predicted interaction. Ball/UFO/spider, ship/wave, and swing use their own cadence profiles.

## 4. Memory and sight-reading

The shared brain stores two action classes:

- `0`: release/wait.
- `1`: press/hold.

Each remembered state has an evidence strength:

- **1 — unconfirmed observation:** seen during an attempt that did not improve accepted progress.
- **4 — proven lesson:** seen in an attempt that improved the accepted route or completed the level.

Unconfirmed examples remain useful for network training at a reduced weight. They cannot overwrite a contradictory lesson unless a new observation is proven. A proven contradictory example can correct an earlier label. When an action-class memory reaches 5,000 entries, low-evidence entries are replaced before proven examples; an unproven observation cannot evict a memory when all entries in that action class are proven.

### Exact recall

An exact binary state key can directly retrieve a decision only when the corresponding lesson is confirmed. This prevents a lone failed attempt from becoming a permanent command. Exact-state entries use a hash index with full-key equality checks rather than repeatedly comparing the complete feature arrays in a tree lookup.

### Fuzzy recall

A coarse context bucket narrows the search by mode, grounded/airborne/flying state, velocity band, nearest object family, approximate distance, and row group. Each action/bucket retains up to 64 candidates ranked by proven evidence, current learning priority, and recency. A cached sparse feature list avoids repeatedly scanning every empty input channel. Same-kind objects may match across a one-cell horizontal/vertical shift with a similarity penalty; mode, grounded/flying state, and player-state features remain strict. Confidence is calculated from the proven subset's agreement and coverage, so large numbers of weak observations cannot drown out or manufacture a high-confidence transfer.

Fuzzy recall can be disabled with **Cross-level sight-reading**. Exact proven recall and the neural model continue to work when it is off.

### Memory persistence

- The shared neural memory is stored in `brain8.txt`.
- Per-level route/search data is stored separately in the Geode save directory.
- New optional brain extensions store proof markers, the RNG state, pending training updates, evidence strengths, quantized replay priorities, and optimizer state (`GDAIBRAIN11`).
- New optional level extensions store mode tags, release windows, candidate/search state, and timing-refinement progress.
- Older brain and level formats are still read where the existing migration code supports them. Keep a backup before updating any release.

Adam first/second moments, optimizer update count, and bias-correction powers are saved in `GDAIBRAIN11`. Older memory files without that extension retain their weights and lessons but start with a fresh optimizer. Neural float values are written using round-trip-safe precision to avoid gradual save/load drift.

## 5. Neural training

The policy is a small fully connected network with a 32-unit tanh hidden layer and a sigmoid press probability. The current input is sparse, so inference and gradient updates iterate over active sensory features rather than multiplying every zero cell. Stored examples also cache their active feature indices; fuzzy recall compares only visible object/state features and nearby same-kind object cells, rather than rescanning the entire empty grid for each memory candidate.

Training uses an Adam-style optimizer with clipped gradients and an evidence-scaled loss. This makes weaker failed-run observations less influential than proven route decisions. Bias-correction powers are updated by recurrence rather than recomputing exponentials on every sample, and optimizer moments persist across restarts in `GDAIBRAIN11`.

### Replay sampler

Each training update chooses from one action class and samples using three bounded paths:

- **55% recent experiences:** helps the model adapt to the section it is currently learning.
- **25% proven-memory attempts:** revisits lessons supported by a route improvement/completion.
- **20% hard-example sampling:** draws a small fixed candidate pool and favours examples with higher stored prediction error.

The selected example's priority is updated from its latest prediction error. Priorities are quantized and persisted. This avoids scanning all 5,000 memories to find the hardest example on every update.

### Incremental training

Training work is queued after an attempt and drained in small slices from the game scheduler. **Fast incremental training** runs 96 updates per scheduler frame; disabling it runs 24 updates per frame. A queued budget is capped and saved so closing the level does not silently discard all pending work.

**Deep learning (more CPU)** raises the update budget after difficult attempts (up to 36,000 updates). It does not activate a GPU backend.

## 6. Jump timing and route search

### Target prediction

The engine estimates horizontal movement from successive world-position samples. A seven-sample rolling window supplies a median speed estimate and median-absolute-deviation uncertainty, making a single camera/position discontinuity less likely to move the predicted target tick. Two similar high-speed samples can confirm a genuine speed-regime change (for example, after a speed portal), while one isolated jump is rejected. The engine estimates ticks to the nearest recognized gameplay target, then subtracts a mode- and object-specific lead so the experiment starts before the collision/action point. Higher speed uncertainty adds a bounded safety lead. Mode transitions reset the estimator so a previous mode does not contaminate the next one.

### Candidate search

When progress stalls, candidate generation focuses near the last meaningful frontier/target rather than mutating an arbitrary distant action. The search can:

- Shift an input later or earlier, starting with coarse 24-tick (0.1-second) changes before smaller offsets.
- Change a hold duration.
- Split a long hold with an explicit release gap.
- Try short taps or paired pulses.
- Use mode-specific hold/release experiments for continuous flight and short-pulse modes.
- Detect a cube jump that lands near its takeoff height and test a route with that jump removed. Removal is only accepted after a real retry validates it.
- Try a different pulse phase after sustained near-zero horizontal movement is detected.

Candidate fingerprints represent effective press/release schedules, so duplicate schedules are skipped. The best accepted route is retained while an unverified candidate is being tested.

### Successful-timing refinement

When a candidate produces a meaningful progress improvement, the optimizer records the changed action as a pivot. It then tests local timing offsets of ±12, ±6, ±3, and ±1 physics ticks, followed by a set of hold durations. If one of these improves progress, the pivot is reset around the better input and the local pass continues. This is a deterministic coordinate search, not a guarantee of a globally optimal route.

## 7. Replay safety and diagnostics

Saved input intervals are tagged with the movement mode in which they were learned. A forward cursor advances through sorted intervals so a long route does not require scanning all previous inputs every physics tick. Explicit release windows override ordinary/forced presses.

When enabled, **Replay verification** saves a lightweight position/velocity/mode/grounded/input trace for the accepted route and compares later replays of the same route fingerprint. It reports `SYNC OK` when samples stay inside tolerances, `DRIFT @tick` at the first sampled mismatch, or `EARLY END @tick` when a replay terminates materially before the accepted trace. The check is extracted into the standalone-tested `compareTraces` helper. A drift is evidence that the route did not replay identically; it does not by itself identify why.

A baseline replay that disagrees with its accepted trace is **quarantined**: its observations are not added to memory, its queued training budget is not spent, and it cannot overwrite the accepted route or move the best-progress frontier. A single divergence does not trigger a new candidate, because a one-off runtime hitch should not rewrite a route. The consecutive-drift streak is persisted in the route save (`GDAI69`). After two consecutive verified baseline divergences, the search is unfrozen and may propose a controlled timing/input experiment. A stable baseline replay resets the streak.

The HUD/log expose attempts, best progress, movement mode, target, experiments, duplicate skips, memories, exact/fuzzy recall, confidence, queued training, refinement steps, mode switches, stall recoveries, and replay status.

## 8. Settings that affect the engine

- **Object-aware timing targets:** includes recognized interactive objects as timing references.
- **Adaptive hold experiments:** gradually broadens test holds while preserving releases.
- **Anti-stall recovery:** tests an alternate pulse train after repeated low horizontal movement.
- **Replay verification:** records and compares accepted-route traces.
- **Deep learning (more CPU):** raises the queued training budget.
- **Cross-level sight-reading:** enables/disables fuzzy memory transfer.
- **Refine successful jump timings:** enables/disables the local timing/hold sweep after progress improvements.
- **Fast incremental training:** selects the per-frame training slice size.
- **Practice Mode checkpoints:** optional checkpoint assistance for compatible classic levels; full-start replay is the recommended diagnosis mode.

## 9. Performance and limitations

The learner is CPU-based. The network is small, memory recall is bucket-bounded, replay uses a forward cursor, and training is divided into small slices. The code does not currently implement CUDA, OpenCL, DirectCompute, or another GPU-training backend. A faster GPU therefore does not accelerate the learning model.

Suggested guidance for the mod's additional workload (not official game requirements):

| | Minimum guidance | Recommended |
|---|---|---|
| OS/game | 64-bit Windows 10, supported Geometry Dash build | Same |
| CPU | 2-core x64 | 4-core x64 or better |
| RAM | 4 GB | 8 GB or more |
| Storage | HDD | SSD |
| GPU | Any GPU that runs the target game | No dedicated GPU upgrade for AI training |

The mod targets Geometry Dash 2.2091 on Windows and Geode SDK 6.2.1. It is not a general-purpose solver for every custom mechanic. Moving hazards, complex triggers, dual-player sections, camera effects, and unusual physics can exceed the current observation model. Ship/wave lookahead is heuristic rather than a full physics simulation. Replay verification detects mismatches but cannot make the game deterministic.

## 10. Building and testing

The full mod build requires the matching Geode SDK and Windows/game integration environment. The standalone search-engine tests require C++23 only:

```sh
clang++ -std=c++23 -O2 -Wall -Wextra -Wpedantic tests/search_tests.cpp -o gdai-search-tests
./gdai-search-tests
```

AddressSanitizer and UndefinedBehaviorSanitizer together (Clang):

```sh
clang++ -std=c++23 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer tests/search_tests.cpp -o gdai-search-tests-sanitized
ASAN_OPTIONS=detect_leaks=1 ./gdai-search-tests-sanitized
```


## 11. Adaptive mutation portfolio (GDAI70)

The search previously rotated through a fixed sequence of experiment types. That guarantees variety, but wastes attempts when a mutation family is a poor fit for the current level or movement mode. The current engine uses an upper-confidence-bound (UCB1-style) portfolio for each movement mode and each per-level search save.

The available operators are:

| Arm | Mutation family | When it is feasible |
|---:|---|---|
| 0 | Insert a release gap into an existing hold | An accepted hold covers the current frontier |
| 1 | Shift/resize a nearby saved input | A nearby saved input exists |
| 2 | Insert a short tap | Always; this is the fallback when no nearby action exists |
| 3 | Release gap followed by a retap | An existing hold covers the frontier |
| 4 | Remove/replace a nearby input with a new pulse | A nearby saved input exists |
| 5 | Mode-specific hold-release-hold cycle | Ship, wave, and swing |

The selector receives an allowed-operator mask before choosing. This is important: an operator that cannot run in the current state is not counted as a failure and cannot remain permanently untried. Each feasible operator gets an initial sample. Later choices balance its observed progress-improvement rate against uncertainty, so a less-tested operator can still be selected when it may be better.

Only trusted candidate results update the portfolio. A candidate earns a reward of 1 when it improves the accepted progress frontier (including a newly validated completion), and 0 when it does not. A replay quarantined by trace verification does not update any operator statistics. The statistics are kept separately by movement mode and saved in the level file under `GDAI70 1`; previous save formats load with empty portfolio statistics and learn them over time.

This policy is not assumed to be universally optimal. It adapts to a level's observed results and continues sampling alternatives. It is especially useful when a level has a persistent local failure and the same mutation family is repeatedly unproductive.

## 12. Sight-reading hot-path improvements

Fuzzy state similarity retains its original weighted matching semantics, but now uses compact fixed-size occupancy masks for visible object cells. The old reference implementation remains available to tests and microbenchmarks. The optimized matcher has no per-candidate heap allocation and uses constant-time occupancy/duplicate checks for the 3×3 neighbourhood search. It is checked against the reference implementation on 3,000 randomized sight pairs.

A bounded 512-entry FIFO cache stores fuzzy-recall results for identical quantized observations. This helps when the player remains inside the same visible grid state for several physics ticks. The cache is runtime-only and is cleared when memory evidence is changed or confirmed, so a newly proven lesson cannot be hidden behind a stale recall result.

## 13. Performance benchmark interpretation

`benchmarks/performance_bench.cpp` provides two reproducible offline measurements:

1. **Similarity kernel:** 300,000 comparisons per round, five rounds, median runtime. It compares the allocation-free matcher with the reference implementation and also checks that the result values match in the unit-test suite.
2. **Mutation portfolio:** 32 fixed seeds × 1,200 trials. Each of five synthetic operator families has a stationary success probability of 5%, 7%, 9%, 11%, or 48%. The UCB selector is compared with fixed round-robin selection using the same pre-generated outcomes.

The recorded run achieved 3.62× speed for the similarity kernel and 2.52× the successful mutations in the synthetic portfolio. These numbers verify the narrow workloads above. They are **not** evidence that Geometry Dash levels are completed 2.52× faster, or that overall gameplay is 50% better. Real in-game comparisons must use the same levels, settings, starting memory, and attempt limits for both versions.


## Trusting new decisions

A single failed attempt is not proof that its button presses were correct. Those observations are retained as weak notes, but the neural network trains only from proven lessons. A lesson becomes proven when a completed run confirms it, when a tested change produces meaningful progress near that changed input, or when the AI clears its previous frontier and safely reaches a new section.

Small percentage changes are not enough to accept a route. After a saved frontier exists, the run must improve by at least 0.15 percentage points and continue for at least 36 additional physics ticks. This reduces the chance that a lucky jump a few pixels farther becomes a trusted rule.
