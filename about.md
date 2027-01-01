# GD AI 6.7.0

GD AI learns Geometry Dash through repeated attempts, visual object sensing, and different control strategies for each player mode. Version 6.7 adds explicit cube/ship/ball/UFO/wave/robot/spider/swing recognition, vertical-velocity sensing, safe-lane visual steering for ship and wave, and hold-release-hold timing experiments for continuous flight modes.

## Key behavior

- **Mode-specific memory:** every learned press interval is tagged with the mode in which it was learned. A cube jump cannot silently become a ship thrust after a portal.
- **Portal transition reset:** the AI releases briefly after a mode change, then uses the new mode's controls.
- **Visual flight steering:** ship and wave use the upcoming hazard/block columns to estimate a safer vertical lane, with vertical velocity used to avoid overshooting.
- **Mode-specific experiments:** ship/swing test longer thrust and release cycles; wave tests shorter direction reversals; UFO, ball, and spider use brief edge-like presses; robot and cube retain variable-height jump learning.
- **Brain migration:** the old `brain6.txt` remains untouched. Its compatible weights and lessons are imported into the expanded `brain7.txt` format, which adds mode and vertical-velocity inputs.
- **Compact HUD:** enabled by default; shows mode, best progress, attempt, speed, current hold/release state, next object, experiment count, and stall count. Disable it in Geode settings for full diagnostics.
- Existing per-level `.v3.txt` filenames remain in use. A `GDAI67` extension stores the mode tags for saved press intervals.

## Settings

- **Compact AI HUD:** ON for a small three-line panel; OFF for detailed diagnostics.
- **Use Practice Mode checkpoints:** ON enables classic checkpoints near the learned frontier; OFF forces full-start attempts. Platformer levels continue to use full-start learning.
- **Object-aware timing targets:** use blocks, hazards, pads, rings, and dash rings as timing references.
- **Adaptive hold experiments:** increase exploratory hold lengths while forcing mode-specific release windows.
- **Anti-stall recovery:** try alternate input pulses when horizontal movement remains nearly zero.

## Build and tests

Target: Windows, Geometry Dash 2.2091, Geode SDK 6.2.1. Build with the Geode SDK configured and run `geode build`. The standalone search tests do not require the SDK:

```sh
g++ -std=c++23 -O2 -Wall -Wextra -Wpedantic tests/search_tests.cpp -o gdai-search-tests
./gdai-search-tests
```

This ZIP is a source project; an installable `.geode` file must be produced by the Geode build environment.
