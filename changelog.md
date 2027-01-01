# Changelog

## 6.8.0
- Fixed predictive obstacle timing: the estimated decision tick is no longer clamped to the current tick when a hazard gets close. This prevents the target from creeping forward into the collision itself and keeps earlier, actionable timing available for the next attempt.
- Reordered early timing experiments to test later/earlier clicks in 24-tick (0.1-second) steps before refining with smaller offsets.
- Bound candidate starts and release gaps to the known playable window so a changed input can actually execute before the previous failure frontier.
- Added same-height landing observation for cube jumps. If a jump returns to its takeoff height, the next candidate removes that input and validates the shorter route in a real retry; failed removals are not accepted.
- Added regression tests for later-click timing and same-height jump-removal proposals, while retaining the existing mode-aware search tests.
- Kept the existing 6.7 save layout and mode-tagged path data compatible; no save migration is required.
- GPU acceleration is not included; search remains CPU-based and does not claim CUDA/OpenCL support.

## 6.7.0
- Added eight separate player-mode features: cube, ship, ball, UFO, wave, robot, spider, and swing, plus four vertical-velocity bins.
- Tag every newly learned press interval with the mode it was learned in; saved intervals from cube no longer continue as ship controls after a mode portal.
- Insert a short release after mode transitions to prevent the previous mode's held input from carrying into the new physics state.
- If a mode has not been learned yet, switch to mode-aware learning immediately instead of replaying another mode's decisions.
- Added visual safe-lane steering for ship and wave using the next visible block/hazard columns and measured vertical velocity.
- Added continuous-flight hold -> release -> hold experiments with separate ship, wave, and swing timing ranges. Ship hold/release experiments are clamped to the known playable window, guaranteeing the release happens before the previous failure point instead of after it.
- Added distinct exploratory hold/release profiles for UFO, ball, spider, robot, and cube.
- Import the old shared `brain6.txt` weights and lessons into the larger `brain7.txt` network without overwriting the old file.
- Added a compact three-line HUD enabled by default; full diagnostics remain available by turning Compact AI HUD off.
- Added the `GDAI67` save extension for per-input mode tags while preserving existing `.v3.txt` level filenames and older save reads.

## 6.6.0
- Fixed the repeat-input loop: a new jump inserted inside an existing hold no longer counts as a different experiment.
- Added explicit release windows that take priority over normal and forced jump presses, allowing long holds to be split into separate timed actions.
- Candidate fingerprints now represent the normalized effective press/release timeline, not just proposed button presses.
- Every failed learning attempt advances to a new unique candidate rather than automatically retrying the same candidate twice.
- Progress is now judged by percentage gain (at least 0.05 percentage points) rather than elapsed ticks alone. The accepted best percentage is not advanced by tiny pixel-only changes, so near-zero progress no longer resets the stuck counter.
- Expanded the timing sweep around the best frontier and added short taps, paired pulses, changed hold lengths, and release-gap duration experiments.
- Added optional movement-stall detection. When horizontal movement remains near zero for consecutive probe windows, the AI temporarily tries an experiment-specific pulse sequence.
- Save tried candidate fingerprints after every death and persist release-gap/candidate/stall metadata in a `GDAI66` extension. A mid-experiment save preserves the last accepted path. Existing `.v3.txt` filenames, `brain6.txt`, and old `GDAI65` reads remain supported.
- HUD now reports candidate tick/length, release-gap count, and movement-stall recoveries.

## 6.5.0
- Fixed duplicate experiment detection: candidate IDs no longer include the attempt number, so repeated timing/hold proposals are genuinely skipped.
- Added object-aware timing targets for blocks, hazards, jump pads, gravity pads, jump rings, special orbs, and dash rings.
- Added a smoothed movement-speed estimate and object-specific lead times for hazards, pads, rings/orbs, and dash rings.
- Added short pulse-pair experiments and shortened-hold-plus-tap experiments to explore release timing rather than only continuous jumps.
- Added adaptive exploratory hold limits that grow after failures, with bounded release windows to prevent endless jump holds.
- Count a one-tick improvement as progress, so small gains are no longer discarded.
- Retain more safe observations before a death and increase training effort on stubborn sections.
- Save experiment counters, the retry candidate, target object, and random generator state in a versioned per-level save extension. Existing `.v3.txt` files and `brain6.txt` remain in use.
- Add target ETA, experiment count, and duplicate-skip count to the on-screen information panel.
- Add settings for object-aware timing targets and adaptive hold experiments.

## 6.1.0
- Fixed candidate replay: timing shifts, hold-length edits, and removed inputs are now executed from the saved candidate path instead of being bypassed by neural decisions after the edit point.
- Treat solid blocks as obstacle targets alongside hazards, allowing the timing sweep to focus on blocks as well as spikes.
- Increased exploration in uncertain sections and scaled learning passes with the number of failed attempts.
- Added a bounded neural hold and short release interval to prevent endless jump-hold loops in unexplored sections; learned path holds remain unchanged.
- Released the input on every death, including full-start mode.
- Made the Practice Mode setting explicit: ON enables classic checkpoint learning; OFF disables Practice Mode and retries from the start.
- Restore the user's original Practice Mode state when the AI is turned off or the level is quit.
- Keep full-start learning for platformer levels to avoid mixing platformer checkpoints with classic step tracking.

# v6.0.0

- Targets Geode SDK 6.2.1 for the current Geometry Dash 2.2091 release line.

- Reworked timing search around the last visible hazard instead of relying on broad random offsets.
- Sweeps increasingly wider timing windows and progressively longer button holds.
- Adds combined-input tests, earlier-input changes, and removal/rewrite strategies after repeated failures.
- Uses estimated player travel speed and hazard distance to place candidate inputs nearer the obstacle.
- Adds separate sensing channels for solid blocks, hazards, touch pads, click rings/orbs, and portals.
- Learns from safe airborne states as well as grounded and flying states.
- Adds optional Practice Mode checkpoint recovery. Once a best progress point exists, it places a checkpoint about four percentage points earlier and retries the difficult section from there.
- Keeps the existing per-level save-file naming and reads v5 path data; stores the expanded shared neural memory in `brain6.txt` so `brain4.txt` remains untouched.

# v5.0.0

- Fixed: some tested jumps were ignored, repeating the same run
- Fixed: better runs could not correct an old lesson
- Fixed: watching could undo a beaten level
- Fixed: practice mode could spoil a saved path
- Fixed: failed timings were repeated after a restart
- A damaged memory file is rebuilt

# v4.0.0

- New brain: a small neural network shared by all levels
- Sees only the layout, never decoration
- Starts out taught to jump spikes
- Can sight read new parts
- Timing tests now look different from each other
- Fixed: memory jumping just before a tested jump
- Fixed: Forget could erase shared memory
- Fixed: saving, green bar overlap, "try" renamed to "Attempt"

# v3.0.1

- When stuck, tries every jump timing in order first
- Memory no longer jumps just before a jump being tested

# v3.0.0

- Six techniques that it switches between when stuck
- Remembers failed experiments between sessions
- Saves more often, and when you pause
- Adds newly seen situations even while following its path
- Fixed the progress bar overlapping the text
- "try" is now "Attempt"

# v2.2.0

- One shared memory (brain.txt) used on every level
- Panel shows what the AI sees and thinks
- Every attempt tests something different
- After winning, looks for a path with fewer jumps
- Carries over 2.0 level progress
- Rough memory helps in situations not seen in detail
- After winning, also tries moving jumps slightly
- Fixed: Forget could erase shared memory

# v2.0.0

- New learning method: no random presses, one tested jump at a time
- Goes back and changes an earlier jump when stuck
- WATCH mode to play what it knows without learning
- Red marker where it is stuck
- New info panel: jumps known, ideas tested, times it went back, replay errors
- Speed up to 16x
- Asks before forgetting a level
- Progress from 1.x is not used: levels are learned again

# v1.1.0

- Far less random pressing
- Removes jumps it does not need
- Presses differently in ship, wave and swing
- New progress bar showing how much of the level it has learned
- Shows how long it has been stuck and how many jumps its best run uses

# v1.0.0

- First release
- Learns levels by trial and error and replays the winning run
- Saves progress for each level
- Pause menu buttons: AI on/off, speed 1x to 8x, forget
- On-screen try number and best percentage
- Test mode while the AI plays
