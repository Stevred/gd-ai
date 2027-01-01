# GD AI 6.6.0

GD AI learns Geometry Dash levels through repeated test attempts. Version 6.6 fixes a repeat-input failure mode: inserting a jump inside an existing long hold no longer counts as a new experiment. It adds explicit release-gap mutations, unique effective input schedules on successive failures, and automatic recovery when horizontal movement nearly stops.

## Install

Build the project with the Geode SDK 6.2.1 for Geometry Dash 2.2091, then place the resulting `stevred.gd-ai.geode` in the Geometry Dash `geode/mods` folder. This repository ZIP contains source code; it is not itself an installable `.geode` mod.

## Build

Use the Geode SDK with `GEODE_SDK` configured, then run `geode build`. The GitHub Actions workflow also builds the Windows mod using the SDK version specified by `mod.json`.

The standalone search tests can be run without the Geode SDK:

```sh
clang++ -std=c++23 -O2 -Wall -Wextra -Wpedantic tests/search_tests.cpp -o gdai-search-tests
./gdai-search-tests
```

## Use

1. Turn on **Auto-Retry** in Geometry Dash settings.
2. Open a level, pause, and select **AI: LEARN**.
3. Choose a speed. The AI automatically begins a test run.
4. In Geode mod settings:
   - **Use Practice Mode checkpoints** ON: classic levels use a checkpoint near the last known frontier. OFF: Practice Mode is disabled for the AI session and deaths restart from the beginning.
   - **Object-aware timing targets** ON: the search estimates input timing from blocks, hazards, pads, rings, and dash rings. OFF: it targets only solid blocks and hazards.
   - **Adaptive hold experiments** ON: the allowed exploratory hold grows after repeated failures, but every long hold still ends with a release window.
   - **Anti-stall recovery** ON: when horizontal progress stays almost zero for several probes, the AI temporarily switches to a varied pulse pattern.
5. Select **AI: WATCH** to replay the best learned path.

## 6.6.0 changes

- Never automatically repeats the exact same failed candidate. Each new death proposes a different effective input schedule.
- Counts real percentage progress, not just extra elapsed ticks. The accepted frontier must improve by at least 0.05 percentage points before the stuck counter resets, so tiny pixel movement cannot keep the learner in the same strategy forever.
- Adds explicit button-up windows that override an existing press hold, so the learner can split a stuck continuous jump into separate timed actions.
- Candidate de-duplication now hashes the final effective press/release timeline. Adding a press inside an existing hold is correctly recognized as no behavioral change.
- Uses an expanding offset sweep around the current frontier, varies release-gap duration, tests short taps and paired presses, and moves or removes nearby inputs.
- Adds optional anti-stall recovery: if horizontal movement remains below a small threshold for repeated observation windows, the AI temporarily substitutes an experiment-specific pulse pattern.
- Saves tried schedule fingerprints after every death and adds a `GDAI66` save extension while preserving existing `.v3.txt` filenames, `brain6.txt`, and compatibility with older `GDAI65` saves. A pause/quit during an experiment saves the last accepted path, not an unverified candidate.
- The HUD reports the last candidate tick/length, active release-gap count, and movement-stall recoveries.

## 6.5.0 changes

- Candidate fingerprints now use the actual strategy, timing, duration, and selected action, not the attempt number. Repeated timing proposals are skipped and counted.
- The timing estimator recognizes interactive pads, rings, and dash rings as well as solid blocks and hazards.
- The object ETA uses a smoothed movement-speed estimate and different lead times for hazards, pads, rings/orbs, and dash rings.
- New path experiments include longer holds, paired presses, short pulse pairs, moving/removing earlier inputs, path rewrites, and shortened holds with a later tap.
- Adaptive exploratory hold limits grow with failed attempts (up to a bounded cap), followed by an explicit release interval. Known replayed holds are not modified by this cap.
- A one-tick improvement now counts as progress instead of requiring a two-tick jump.
- The learner retains more useful pre-death observations and spends more training iterations on difficult sections.
- The per-level file stores experiment counters, candidate metadata, target object, and random search state. Existing `.v3.txt` filenames and `brain6.txt` are kept.
- The info panel shows the current object target, experiment count, and skipped duplicates.

## Compatibility and limitations

- Target: Windows, Geometry Dash 2.2091, Geode SDK 6.2.1.
- The AI marks its attempts as test-mode play; do not expect it to award stars or normal completion credit.
- Object classes are useful cues, not a full simulation of game physics. Moving objects, complex triggers, dual sections, and non-deterministic mechanics may still need many attempts or may not be learned reliably.
- Practice Mode checkpoint assist applies to classic levels. Platformer levels use full-start learning because their checkpoint mechanics do not share the classic tick counter.
- The search tests inputs, not a perfect physics model. Faster game speed can make observation and timing less reliable; use 1x while diagnosing a stuck section.

## License

MIT. See [LICENSE](LICENSE).
