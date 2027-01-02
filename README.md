# GD AI v7.0.1

GD AI learns Geometry Dash levels through repeated attempts, mode-aware input experiments, and replayed button schedules. Version 7.0.1 combines replay reliability with a faster shared memory system: it can recognize similar situations across different levels, prioritize new useful experiences, and reduce random exploration when it has strong evidence.

## Project overview

GD AI is a Geode mod that learns input schedules for Geometry Dash. It is not a pre-recorded bot: it observes gameplay objects, tests input changes, evaluates progress, remembers useful situations, and replays its best accepted route.

| | Project information |
|---|---|
| Mod ID | `stevred.gd-ai` |
| Version | `v7.0.1` |
| Target game | Geometry Dash `2.2091` (Windows) |
| Geode SDK | `6.2.1` |
| Language | C++23 |
| License | MIT |

## Main features

- **Eight movement modes:** cube, ship, ball, UFO, wave, robot, spider, and swing.
- **Forward sight-reading:** compact 12×7 object grid with movement mode, grounded/flying state, and vertical-velocity band.
- **Shared cross-level memory:** proven situations can guide similar layouts on other levels, including small one-cell perception shifts, with confidence based on similarity and proven evidence quality.
- **Proof-aware lessons:** failed-run observations are weaker than memories from an attempt that improves progress or completes the level.
- **Fast exact lookup:** hash-based state lookup speeds up retrieval of previously learned situations.
- **Ranked sight-reading buckets:** keeps up to 64 high-value examples per action/context bucket so old proven lessons survive memory churn.
- **Allocation-free fuzzy matching:** compares visible objects with compact occupancy masks instead of repeated vector scans and per-candidate heap allocations.
- **Repeated-sight cache:** reuses fuzzy recall results for identical quantized observations, with a bounded 512-state FIFO cache invalidated whenever memory evidence changes.
- **Adaptive mutation portfolio:** a per-level, per-movement-mode UCB selector learns which feasible experiment families actually improve progress; it does not waste trials on operators that cannot apply at the current frontier.
- **Prioritized training:** combines recent experiences, proven examples, and hard examples the network still predicts poorly.
- **Persistent optimizer state:** resumes Adam moments and bias correction after restart, instead of restarting the optimizer on every load.
- **Higher-fidelity saves:** writes neural parameters with round-trip-safe float precision.
- **Incremental training:** queued work is divided into small frame slices rather than running the complete training budget on the death callback.
- **Adaptive timing:** predicts target arrival, tightens decision cadence near interactions, and tests coarse then fine timing changes.
- **Successful-timing refinement:** tunes the timing and hold duration of an action that has already improved progress.
- **Mode-aware schedules:** saved presses are tagged by movement mode; explicit release gaps survive replay and portal transitions.
- **Ship/wave lookahead:** a bounded dynamic-programming planner uses visible obstacle lanes to choose a safer vertical direction.
- **Replay verification and quarantine:** compares sampled movement traces for repeated runs of the same accepted route. A drifted baseline replay is excluded from memory/training and cannot replace the accepted route; after two consecutive verified drifts, controlled search is allowed to resume.
- **Robust target-speed estimation:** uses a rolling median/MAD estimate to ignore single position discontinuities while still adapting after repeated samples confirm a genuine speed change.
- **Anti-stall and simplification:** tests alternate pulses when motion stalls and validates potentially unnecessary cube-jump removal.

The complete explanation of perception, decisions, memory, training, jump timing, replay, and limitations is in [docs/AI_ENGINE.md](docs/AI_ENGINE.md).

## Performance benchmarks

Run the reproducible microbenchmarks with:

```sh
g++ -std=c++23 -O3 -DNDEBUG -march=native benchmarks/performance_bench.cpp -o gdai-performance-bench
./gdai-performance-bench
```

The benchmark compares the allocation-free similarity kernel against the retained reference implementation over 300,000 comparisons per round (median of five rounds), then evaluates the adaptive operator selector against round-robin selection over 32 deterministic seeds × 1,200 synthetic trials. On the recorded run, the similarity kernel was **3.56× faster (71.9% less time)** and the UCB portfolio selected **2.52× as many successful mutations (151.7% more)**. The portfolio benchmark intentionally uses stationary synthetic success rates of 5%, 7%, 9%, 11%, and 48%; it demonstrates the selector's adaptation, not a measured Geometry Dash completion-rate improvement. In-game progress still needs to be benchmarked on real levels. Full measurements and reproduction details are in [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md).

## Install and compatibility

This repository ZIP contains **source code**, not an installable `.geode` file. Build it with the matching Geode SDK, then place the built `stevred.gd-ai.geode` in the Geometry Dash `geode/mods` folder.

- **Target game:** Geometry Dash 2.2091 (Windows)
- **Target Geode SDK:** 6.2.1
- **Mod identifier:** `stevred.gd-ai`
- **Required language standard:** C++23

## Build and tests

Set `GEODE_SDK` to the Geode SDK directory and run `geode build` from the project root.

The standalone search-engine tests require only a C++23 compiler:

```sh
clang++ -std=c++23 -O2 -Wall -Wextra -Wpedantic tests/search_tests.cpp -o gdai-search-tests
./gdai-search-tests
```

Undefined-behavior sanitizer check with Clang:

```sh
clang++ -std=c++23 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer tests/search_tests.cpp -o gdai-search-tests-sanitized
ASAN_OPTIONS=detect_leaks=1 ./gdai-search-tests-sanitized
```

GitHub Actions runs the standalone tests and the Geode build workflow. A local source-only test pass does not replace building and testing the mod in the target game.

## Settings

| Setting | Default | Purpose |
|---|---:|---|
| Show AI info | On | Display the HUD and diagnostics. |
| Show stuck marker | On | Mark the best-progress frontier. |
| Use Practice Mode checkpoints | Off | Optional checkpoint assistance for compatible classic levels. Full-start is better for replay diagnosis. |
| Object-aware timing targets | On | Include recognized interactive objects in target timing. |
| Adaptive hold experiments | On | Expand candidate holds while preserving releases. |
| Anti-stall recovery | On | Test a different pulse pattern after sustained near-zero movement. |
| Compact AI HUD | On | Show a smaller status panel. |
| Replay verification | On | Record/compare movement traces for accepted routes. |
| Deep learning (more CPU) | Off | Increase the queued training budget after difficult attempts. |
| Cross-level sight-reading | On | Reuse proven decisions from similar contexts. |
| Refine successful jump timings | On | Test local timing/hold changes after progress improves. |
| Fast incremental training | On | Process 96 rather than 24 training updates per scheduler frame. |

## Performance guidance

These are **GD AI workload estimates**, not official Geometry Dash system requirements:

| Component | Minimum guidance | Recommended |
|---|---|---|
| OS / game | 64-bit Windows 10, target Geometry Dash build | Same |
| CPU | 2-core x64 | 4-core x64 or better |
| Memory | 4 GB RAM | 8 GB or more |
| Storage | HDD | SSD |
| GPU | Any GPU that runs the target game | No dedicated GPU upgrade for AI training |

The learner is CPU-based. The current source does **not** implement CUDA, OpenCL, DirectCompute, or GPU training. A faster GPU will not make the learning model train faster. The neural network is small, recall is bucket-bounded, route replay uses a forward cursor, and training is spread across frames. See [docs/AI_ENGINE.md](docs/AI_ENGINE.md) for details.

## Upgrade and save notes

- Back up the existing GD AI save folder before replacing a previous release.
- Keep existing `brain6.txt` and `brain7.txt` files as backups. The updated learner creates `brain8.txt`. On first launch it imports the old observations, clears old trust labels that may have come from lucky failed attempts, and rebuilds the network safely. Per-level progress files are kept.
- Per-level save extensions preserve mode tags, release windows, candidate/search state, timing-refinement progress, baseline replay-drift streak (`GDAI69`), and per-mode mutation-portfolio statistics (`GDAI70`). Older formats are read through the existing migration paths.
- Optimizer moments, update count, and bias-correction powers are now persisted in `GDAIBRAIN11`; the neural weights use round-trip-safe float precision.
- Fuzzy recall cache entries are runtime-only and are rebuilt automatically; they are not required for save compatibility.
- For a reproducible timing diagnosis, use 1× speed, leave Replay Verification on, and keep Practice Mode checkpoint assistance off.

## Known limitations

Replay verification detects divergence; it does not make Geometry Dash's simulation deterministic. A drift warning can indicate variable frame timing, an unexpected game-state reset, object/trigger behaviour, or a difference in the replay environment. When a comparable accepted trace exists, drifted baseline attempts are quarantined so they do not train the network or overwrite the known-good route. Two consecutive verified baseline drifts allow the search to test a new candidate rather than looping forever. Moving objects, complex triggers, dual-player sections, and custom mechanics can require manual testing. Ship/wave steering is heuristic rather than a full physics simulation. Same-height jump removal is tested as a candidate, not assumed safe. The AI marks attempts as test-mode play; it does not award normal completion credit.

## Documentation

- [AI engine architecture](docs/AI_ENGINE.md)
- [Save-format and migration reference](docs/SAVE_FORMATS.md)
- [Changelog](changelog.md)
- [Offline benchmark results](BENCHMARK_RESULTS.md)
- [Contributing and bug reports](CONTRIBUTING.md)
- [Project overview](about.md)
- [License](LICENSE)


## Learning trust update

The latest v7.0.1 source creates `brain8.txt`. It leaves `brain7.txt` untouched, imports the saved examples, removes old trust from decisions that may have come from one lucky failed attempt, and rebuilds the neural model safely. Your per-level best paths are not deleted.
