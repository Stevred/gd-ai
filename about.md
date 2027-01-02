# GD AI v7.0.1

GD AI learns Geometry Dash through repeated attempts, mode-aware input experiments, shared cross-level memory, and saved route replay. Version 7.0.1 upgrades both reliability and learning speed with proven-memory recall, bounded fuzzy sight-reading, prediction-error-based replay, incremental training, adaptive decision cadence, and local refinement of successful timings.

## What the AI does

The mod observes recognized gameplay objects in front of the player, combines that scene with the current movement mode and player state, chooses an input, and evaluates the resulting progress. It does not simply replay a downloaded solution. It constructs and improves its own saved input route through repeated experiments.

## Major v7.0.1 systems

- **Cross-level fuzzy sight-reading:** searches the same movement mode and nearby object/distance context, then compares a bounded set of ranked stored lessons. Same-kind objects can match across a one-cell perception shift, while movement mode and grounded/flying state remain strict.
- **Proof-aware memory:** lessons from progress-improving/completing attempts are marked proven. Failed-run observations remain weaker and cannot independently create high-confidence fuzzy actions.
- **Protected proven memories:** low-evidence lessons are considered for replacement before proven decisions when memory reaches its per-action capacity. A new proven lesson may replace a low-priority mastered lesson, while high-priority proven examples stay protected.
- **Fast exact lookup:** a hash index retrieves exact sensory states without repeated tree comparisons across the full feature array.
- **Prediction-error replay:** recent examples, proven examples, and a small pool of high-error examples are sampled during training. Per-example priorities are updated and saved.
- **Recall bucket protection:** each context/action bucket keeps up to 64 ranked examples. Proven decisions remain available when newer observations arrive, and weak evidence cannot drown out proven agreement.
- **Sparse similarity cache:** each stored lesson keeps its active feature indices so fuzzy matching does not repeatedly scan every empty channel in the sensory grid.
- **Incremental training:** training is queued after attempts and processed in 24 or 96 update slices per game scheduler frame, based on the Fast incremental training setting.
- **Adaptive decision cadence:** the control policy checks more frequently as a predicted target approaches; each movement-mode family has a cadence profile.
- **Successful timing refinement:** after a candidate improves progress, a local coordinate sweep tests nearby input times and hold durations.
- **Ship/wave lookahead:** a six-column dynamic-programming lane planner evaluates obstacle risk, vertical travel effort, and clearance from the top/bottom edges.
- **Eight control modes:** cube, ship, ball, UFO, wave, robot, spider, and swing, with mode-tagged schedules and mode-specific hold/release behaviour.
- **Object-aware timing:** estimates the number of ticks to a recognized target from smoothed player movement and applies mode/object-specific lead time plus a bounded speed-uncertainty margin.
- **Candidate diversity:** fingerprints effective button schedules, tests later/earlier timing offsets, hold changes, short pulses, release gaps, and potential same-height cube-jump removal.
- **Replay verification and quarantine:** compares position/velocity/mode/grounded/input traces for a repeated accepted route, detects early termination, and prevents drifted baseline attempts from poisoning the brain or accepted route. After two consecutive verified drifts, controlled search resumes.
- **Robust target timing:** a seven-sample median/MAD speed estimator rejects single position jumps while adapting to consistent speed changes.
- **Anti-stall recovery:** detects sustained near-zero horizontal movement and temporarily tests a different pulse sequence.

## Memory and files

- Shared neural model and lesson memory: `brain8.txt`.
- New optional brain metadata: `GDAIBRAIN8` stores proof/RNG data; `GDAIBRAIN9` stores queued training and evidence strengths; `GDAIBRAIN10` stores per-lesson priorities; `GDAIBRAIN11` stores Adam optimizer moments, update count, and bias-correction powers.
- Per-level saves store the accepted route and search state, including optional mode, release-window, and timing-refinement extensions.
- Per-level trace files record replay verification samples when Replay verification is enabled.

The trained weights, lessons, evidence, priorities, pending training queue, and optimizer state persist. Neural values are written with round-trip-safe float precision. Older brain files without `GDAIBRAIN11` retain their learned weights and lessons but start with a fresh optimizer.

## Performance

The learner is CPU-based. It uses sparse neural inputs, bounded memory buckets, a small candidate pool for hard-example selection, a forward cursor for route replay, and incremental training slices. CUDA, OpenCL, DirectCompute, and GPU training are not implemented. A dedicated GPU upgrade is not required for AI training.

Suggested guidance for the additional mod workload (not official game requirements):

| | Minimum guidance | Recommended |
|---|---|---|
| OS/game | 64-bit Windows 10, target game version | Same |
| CPU | 2-core x64 | 4-core x64 or better |
| RAM | 4 GB | 8 GB or more |
| Storage | HDD | SSD |
| GPU | One that runs the target game | No AI-specific upgrade |

## Replay diagnosis

The HUD/log expose attempts, best progress, movement mode, target, experiments, duplicate skips, memories, exact/fuzzy recall, confidence, queued training, refinement steps, mode switches, stall recoveries, and replay status. `SYNC OK` means the repeated route stayed within trace tolerances; `DRIFT @tick` marks the first sampled mismatch. A drift identifies a difference, not its cause.

## Build and verification

Target: Windows, Geometry Dash 2.2091, Geode SDK 6.2.1. Set `GEODE_SDK` and run `geode build`. The standalone C++23 tests do not require the Geode SDK:

```sh
g++ -std=c++23 -O2 -Wall -Wextra -Wpedantic tests/search_tests.cpp -o gdai-search-tests
./gdai-search-tests
```

This repository is a source project; an installable `.geode` must be built with the matching Geode SDK and verified in Geometry Dash. See [the full AI engine documentation](docs/AI_ENGINE.md), [save-format reference](docs/SAVE_FORMATS.md), [README](README.md), and [changelog](changelog.md).


## v7.0.1 engineering details

The search now uses a per-level, per-movement-mode adaptive mutation portfolio, so it can prioritize experiment families that have actually improved progress on that level. Sight-reading uses an allocation-free weighted matcher plus a bounded cache for repeated quantized observations. These improvements have offline equivalence/performance benchmarks; real level completion-rate improvements still need in-game measurement.


## Learning-trust correction

- Failed attempts are stored as unconfirmed notes. They do not train the neural network until a later genuinely improved route confirms the decision.
- Tiny progress changes no longer count as a successful route: an established route must improve by at least 0.15 percentage points and survive at least 36 additional physics ticks.
- After repeated failures at a cube obstacle, the AI tests the route with the nearby jump removed.
- Old timing-refinement queues are cleared on load so an older version cannot keep making tiny edits to a bad jump.
- The new shared brain is `brain8.txt`; `brain7.txt` is kept untouched as a backup.
