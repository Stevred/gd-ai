# GD AI Changelog

## Release history

## v7.0.1 — False-positive jump learning fix

### Fixed
- Fixed: one lucky jump from a failed attempt could be reinforced by thousands of neural training updates and become a repeated habit. Failed-run observations are now saved as unconfirmed notes and are not used to train the network until they are backed by real progress.
- Fixed: tiny progress changes could be accepted as a better route, causing the timing optimizer to make endless small adjustments around a jump that had not actually cleared the obstacle.
- Fixed: older saved fine-tuning queues could continue adjusting a bad jump after upgrading. They are cleared when an older per-level save is loaded.

### Changed
- A route beyond the first saved frontier must improve by at least 0.15 percentage points and survive at least 36 additional physics ticks before it is accepted as better. The first run uses a smaller threshold so the AI can establish an initial route.
- Only the tested input area and the newly cleared section are confirmed by a successful experiment. Unrelated parts of a replay are no longer automatically promoted to trusted memory.
- Neural training now samples only trusted lessons. Weak observations are kept for future comparison but cannot teach the AI to repeat a lucky action.
- Added a direct test that removes the nearby cube jump after three failed retries at the same obstacle. The original route is restored unless the no-jump test makes meaningful progress.
- Existing `brain7.txt` observations are imported into a new `brain8.txt`, but old trust labels and neural weights are reset to remove potentially incorrect learned habits. `brain7.txt` is left untouched as a backup.
- Per-level best paths and progress files remain intact.
- Kept the public mod description unchanged.

### Tests
- Added regression coverage for failed-run observations not training the network, safe brain migration, tiny progress being rejected, and explicit removal of a repeated nearby jump.

All version numbers below are prefixed with `v`. This file records the known released versions. Versions `v6.2.0` through `v6.5.0` are intentionally omitted because they were not released in the project's version history.

## v7.0.0 — Learning engine overhaul

### Added — faster sight-reading and stronger memory
- Added **evidence-weighted memory** with separate trust and training signals. Failed-run observations are stored as unconfirmed examples; experiences from an attempt that improves the accepted route or completes the level are marked proven.
- Added **protected proven lessons**. At the 5,000-entry-per-action limit, low-evidence memories are considered for replacement first. An unproven observation cannot evict a proven lesson when all entries in that action class are proven; a new proven lesson can rotate out a low-priority mastered lesson while hard proven lessons remain protected.
- Added **cross-level fuzzy sight-reading** using mode, grounded/flying state, vertical-velocity band, nearest object family, distance band, and row group to find related situations without requiring an exact state-key match.
- Replaced tree-based exact-state lookups with a hash index and full-key equality checks to reduce repeated comparisons of the large binary sight representation.
- Added a hard confidence gate to fuzzy recall: unproven-only memories can contribute to training but cannot independently create high-confidence cross-level control.
- Added **priority experience replay**. Training draws from recent lessons, proven lessons, and a bounded pool of hard examples with larger prediction error.
- Added persistent per-lesson replay priorities in the `GDAIBRAIN10` memory extension. Priorities update as the network improves and survive save/load.
- Added **incremental training queueing**. Training is split into bounded per-frame slices instead of running the entire post-death budget in one synchronous block.
- Added persistence for pending training updates and evidence strengths in `GDAIBRAIN9`; retained the existing `GDAIBRAIN8` proof/RNG extension and older memory readers.
- Added **adaptive decision cadence**: control decisions become more frequent as the predicted target interaction approaches, with separate cadence profiles for each movement-mode family.
- Added **successful-action timing refinement**. After a meaningful progress improvement, the optimizer tests nearby timing changes (±12, ±6, ±3, ±1 physics ticks) and a sequence of hold lengths around the successful action.
- Added a six-column dynamic-programming flight-lane planner for ship/wave steering, including movement cost, collision risk, and edge-clearance penalties.
- Added `docs/AI_ENGINE.md`, documenting perception, the action-selection order, memory, neural training, target prediction, timing search, replay verification, settings, performance, and limitations.
- Added contributor guidance and structured GitHub bug/feature issue templates.

### Added in the follow-up engineering pass
- Added **spatially tolerant sight-reading**. Same-kind objects can match across a one-cell shift in the 12×7 perception grid, with lower similarity for shifted matches than exact matches. Mode, grounded/flying state, and player-state features remain strict so a visually similar but mechanically different situation is not treated as identical.
- Added **ranked recall buckets**. Each action/bucket retains up to 64 candidates ranked by proven evidence, current learning priority, and recency. Older proven situations no longer disappear from sight-reading simply because many newer observations entered the same bucket.
- Changed fuzzy-confidence calibration to use the **proven subset's own agreement and coverage**. Large volumes of weak examples can no longer dilute a proven lesson or overwhelm it by sheer count; weak examples remain available to the lower-weight neural training path.
- Added cached sparse active-feature lists for stored memories. Fuzzy matching now compares only active object/state features instead of repeatedly scanning the full 858-channel vector for every candidate.
- Added `GDAIBRAIN11` to persist Adam first/second moments, optimizer update count, and bias-correction powers. Learning can continue with the same optimizer state after restarting rather than discarding momentum on every load.
- Replaced per-update `pow(beta, step)` bias correction with a numerically equivalent recurrence, removing two exponentiation calls from each sampled training update.
- Changed neural save serialization to `max_digits10` float precision so weights and optimizer moments round-trip without the loss from the default six-significant-digit stream format.

### Improved — learning quality and timing
- Changed replay sampling to 55% recent experiences, 25% proven-memory sampling, and 20% hard-example sampling from a fixed candidate pool. The proportions are sampling paths, not a guarantee that every batch contains exactly those ratios when a category is empty.
- Updated training priority from the latest prediction error, so persistently difficult states receive more attention while solved examples gradually lose priority.
- Kept failed-run evidence at reduced training weight; a failed attempt cannot flip a contradictory stored decision without later proven evidence.
- Adapted target-decision cadence by control mode and remaining ticks to the nearest target, providing finer control near interactions without forcing every mode to run per-tick inference across an entire level.
- Kept target-time estimation mode-aware and added a bounded safety lead based on movement-speed variance.
- Preserved the accepted route while candidate edits are being tested. A candidate only becomes the new best route after meaningful progress gain or level completion.
- Retained coarse timing search before fine timing sweeps, explicit release gaps, mode-tagged button intervals, portal release windows, anti-stall pulse recovery, and validated same-height cube-jump removal.
- Kept memory lookup and hard-example selection bounded so the learner does not scan the full memory bank on every query/update.

### Fixed and hardened
- Fixed fuzzy sight-reading being able to trust a lone unproven failed-run observation too strongly.
- Fixed a proven cross-level lesson being drowned out by a large number of newer unproven states in the same context bucket, including when those weak examples recommended the opposite action.
- Fixed optimizer momentum and float-precision loss across save/load cycles; the optimizer state is now versioned and validated independently from older memory records.
- Fixed new memory metadata alignment when a lesson is replaced or a contradictory proven lesson corrects an older one.
- Clamped loaded timing-refinement state and limited the number of lesson records read from a memory file.
- Clamped neural output before sigmoid evaluation to avoid exponential overflow from unusually large saved weights.
- Preserved route schedules' explicit neutral/release periods across movement-mode changes.
- Retained the v6.8 fix for empty candidate schedules, preventing a removed-only jump candidate from falling back to an unplanned neural press.

### Added in the stability/performance follow-up
- Added a reusable, standalone-tested replay-trace comparator that detects both sampled position/mode/input drift and attempts that terminate materially before the accepted trace. The previous comparison could report only "too few matching samples" when an identical route died unusually early.
- Added **baseline replay quarantine**. If a repeat of the accepted route diverges from its saved trace, that attempt cannot replace the accepted path, advance the best-progress frontier, add memory lessons, or spend the queued neural-training budget. This prevents unstable replays from teaching contradictory behaviour.
- Added a persisted consecutive-drift streak in the append-only `GDAI69` route extension. One isolated divergence is ignored; two consecutive verified baseline divergences unlock a new controlled search candidate. A stable baseline replay resets the streak, preventing permanent lockout.
- Added the drift streak to both compact and full HUD diagnostics, and made the last-attempt message explicitly say when the attempt was quarantined.
- Replaced the target ETA's simple speed moving average with a seven-sample rolling median and median absolute deviation. This rejects isolated position discontinuities while still adapting to a genuine speed portal after two similar high-speed samples. Backward/teleport position deltas no longer become positive speed measurements through an absolute-value conversion.
- Added regression coverage for clean trace matches, position drift, early termination with too few samples, replay quarantine, drift-streak save/load, search resumption after repeated drift, stable-replay streak reset, isolated position outliers, and confirmed speed-regime changes.

### Compatibility and performance
- Retains `brain7.txt` as the shared neural memory file and appends optional versioned metadata rather than overwriting the old base format. New `GDAIBRAIN11` state is optional; older brains load with a fresh optimizer while retaining their learned weights and lessons.
- Retains per-level save compatibility through the existing `GDAI65`–`GDAI68` optional extension chain.
- Uses CPU training. CUDA, OpenCL, DirectCompute, and GPU neural training are **not implemented**.
- Adds PC guidance for contributors and players: 2-core x64/4 GB RAM as minimum workload guidance; 4-core x64/8 GB RAM and SSD recommended. These are estimates for mod overhead, not official game requirements.

### Validation
- Expanded the standalone regression suite to cover incremental training persistence, proven-memory protection, coarse-to-fine timing refinement, fuzzy-recall toggle, multi-column flight planning, mode-aware target lead, unproven fuzzy-memory confidence, priority persistence/update, adaptive decision cadence, one-cell spatial sight shifts, bucket-churn retention, weak conflicting examples, and exact optimizer-state continuation.
- All 46 standalone C++23 regression test functions pass under optimized GCC compilation with `-Wall -Wextra -Wpedantic`.
- The updated 46-test suite passes GCC UndefinedBehaviorSanitizer. An AddressSanitizer build of this latest follow-up exceeded the available command time limit, so ASan is not claimed for these latest changes.
- The Geode SDK/game runtime is not available in the source-editing environment; a Geode package build and in-game verification are not claimed here.


### Additional adaptive-learning and performance pass

### Faster sight-reading
- Replaced per-candidate dynamic allocation and repeated linear duplicate scans in weighted spatial similarity with fixed-size occupancy masks.
- Preserved the original similarity scoring and matching order; added randomized equivalence tests against the reference implementation.
- Added a bounded 512-state cache for repeated quantized observations. Cache entries are invalidated whenever proven memory is added, upgraded, or corrected.
- Fixed a full-memory replacement issue that could insert the replacement lesson into its recall bucket twice, unintentionally giving that lesson extra voting weight.

### Adaptive search strategy
- Added a UCB-based mutation portfolio, tracked independently for each movement mode and saved per level.
- Learns which feasible mutation families produce actual progress rather than rotating through a fixed sequence forever.
- Added feasibility masks so unavailable mutations are skipped instead of being silently converted into another operator.
- Separates release-gap, shift/resize, tap insertion, release-and-retap, replacement pulse, and continuous-flight hold/release experiments.
- Only trusted candidates that pass replay quarantine update the mutation portfolio.
- Added `GDAI70` save extension for per-mode attempts and reward totals; older level saves remain readable.

### Verification and measured benchmarks
- Added randomized equivalence coverage for 3,000 sight-pair comparisons.
- Added a deterministic 32-seed synthetic mutation portfolio benchmark (1,200 trials per seed).
- Recorded 3.56× similarity-kernel speed (71.9% less runtime) against the reference implementation on the benchmark host.
- Recorded 2.52× successful mutation selection (151.7% more successes) than round-robin in the specified synthetic portfolio.
- Added tests for cache reuse, portfolio feasibility, portfolio save/load, and duplicate-free full-memory replacement.
- These benchmark results apply only to the measured kernel and synthetic selection task; real gameplay improvement remains unmeasured pending in-game tests.

## v6.8.0
- Fixed predictive obstacle timing: the estimated decision tick is no longer clamped to the current tick when a hazard gets close.
- Reordered early timing experiments to test later/earlier clicks in 24-tick (0.1-second) steps before refining with smaller offsets.
- Bound candidate starts and release gaps to the known playable window so a changed input can execute before the previous failure frontier.
- Added same-height landing observation for cube jumps. If a jump returns to its takeoff height, the next candidate removes that input and validates the shorter route in a real retry; failed removals are not accepted.
- Added regression tests for later-click timing and same-height jump-removal proposals.
- Kept the existing 6.7 save layout and mode-tagged path data compatible; no save migration is required.

## v6.7.0
- Added eight player modes: cube, ship, ball, UFO, wave, robot, spider, and swing, plus four vertical-velocity bins.
- Tagged every learned press interval with the mode in which it was learned; a cube action no longer carries through a ship portal as ship thrust.
- Inserted a short release after mode transitions and began mode-aware learning immediately in unseen modes.
- Added visual safe-lane steering for ship and wave using upcoming object columns and measured vertical velocity.
- Added mode-specific hold/release experiments for continuous flight and short pulses for UFO, ball, spider, robot, and cube.
- Imported the old shared `brain6.txt` weights and lessons into `brain7.txt` without overwriting the old file.
- Added a compact three-line HUD and the `GDAI67` save extension for per-input mode tags.

## v6.6.0
- Fixed repeated-input experiments falsely treated as different candidates.
- Added explicit release windows that can split long holds.
- Candidate fingerprints now represent the effective press/release timeline.
- Every failed learning attempt advances to a unique candidate rather than automatically retrying the same candidate.
- Progress is judged by percentage gain instead of elapsed ticks alone.
- Expanded timing experiments with short taps, paired pulses, changed hold lengths, release gaps, and optional movement-stall recovery.
- Persisted experiment history and release-gap metadata while retaining the accepted best path.

## v6.1.0
- Fixed candidate replay for timing shifts, hold edits, and removed inputs.
- Treated solid blocks as obstacle targets alongside hazards.
- Increased exploration in uncertain sections and scaled learning passes after failures.
- Added bounded neural holds and short release intervals to prevent endless jump-hold loops.
- Released input on every death, including full-start mode.
- Made Practice Mode checkpoint behaviour explicit and restored the user's original setting when the AI is disabled or the level is quit.
- Kept full-start learning for platformer levels.

## v6.0.0
- Targeted Geode SDK 6.2.1 for Geometry Dash 2.2091.
- Reworked timing search around visible hazards, with wider timing sweeps and longer holds.
- Added combined-input tests, earlier-input changes, and removal/rewrite strategies after repeated failures.
- Estimated player speed and hazard distance to place candidate inputs nearer the obstacle.
- Added sensing for blocks, hazards, pads, rings/orbs, and portals.
- Added optional Practice Mode checkpoint recovery for classic levels.
- Preserved older per-level saves and moved expanded shared neural memory to `brain6.txt`, leaving `brain4.txt` untouched.

## v5.0.0
- Fixed tested jumps being ignored and the same run repeating.
- Fixed better runs failing to correct an old lesson.
- Fixed WATCH mode undoing a beaten level.
- Fixed Practice Mode spoiling a saved path.
- Fixed failed timings repeating after restart.
- Rebuilds a damaged memory file.

## v4.0.0
- Added a small neural network shared by all levels.
- Learns from layout objects rather than decoration.
- Starts with basic spike-jump lessons and can sight-read new sections.
- Improved timing experiments and fixed memory jumping just before a tested jump.
- Fixed shared-memory deletion and several HUD/save issues.

## v3.0.1
- Tries jump timings in order when stuck.
- Prevents memory from jumping just before a timing experiment.

## v3.0.0
- Added six techniques that switch when the AI gets stuck.
- Saves failed experiments between sessions and saves more often, including on pause.
- Adds newly observed situations while following its known path.
- Fixed progress-bar overlap and renamed "try" to "Attempt".

## v2.2.0
- Added one shared `brain.txt` memory used by every level.
- Added an information panel showing what the AI sees and thinks.
- Each attempt tests a different idea.
- After winning, searches for paths with fewer jumps and tries moving jumps slightly.
- Carries over v2.0 level progress and uses rough memory for situations not seen in detail.
- Fixed shared-memory deletion.

## v2.0.0
- Replaced random pressing with a tested-jump-at-a-time learning method.
- Goes back and changes an earlier jump when stuck.
- Added WATCH mode, a stuck marker, and a detailed learning information panel.
- Added speed controls up to 16x and confirmation before forgetting a level.
- Progress from v1.x is relearned rather than migrated.

## v1.1.0
- Greatly reduced random pressing.
- Removes jumps it does not need and uses different control behaviour in ship, wave, and swing.
- Added a learning progress bar and diagnostics for stuck time and jump count.

## v1.0.0
- First release.
- Learns levels by trial and error and replays the winning run.
- Saves progress per level.
- Added AI on/off, speed, forget controls, attempt count, best percentage, and test mode.

## v7.0.0 — Build compatibility fix
- Fixed a free-function qualifier that stopped the Windows Geode build.
- Added a forward declaration for the input-release helper used by checkpoint recovery.
- Explicitly converts the player's vertical velocity to the trace sample's float type.
