# GD AI 6.8.0

GD AI learns Geometry Dash levels through repeated attempts and mode-aware input experiments. Version 6.8 keeps the eight-mode learner and adds coarser timing exploration, same-height jump-removal experiments, and an obstacle target that does not drift forward into the collision tick.

## Install

Build with Geode SDK 6.2.1 for Geometry Dash 2.2091, then place the produced `stevred.gd-ai.geode` in the Geometry Dash `geode/mods` folder. This ZIP contains source code, not an already compiled `.geode` mod.

## Build

Configure `GEODE_SDK`, then run `geode build`. The GitHub Actions workflow builds the Windows mod and runs the standalone search tests.

```sh
g++ -std=c++23 -O2 -Wall -Wextra -Wpedantic tests/search_tests.cpp -o gdai-search-tests
./gdai-search-tests
```

## What's new in 6.8.0

- Eight distinct mode inputs: cube, ship, ball, UFO, wave, robot, spider, and swing.
- Fixed obstacle decision targets creeping forward to the current tick as hazards approached. The predicted earlier decision tick is retained, allowing the next attempt to change the jump before the collision instead of experimenting at the death point.
- Reordered the early timing sweep to test later and earlier inputs in 24-tick (0.1-second) increments before spending attempts on tiny adjustments. Candidate timing and release gaps are bounded so the changed input can execute before the known failure frontier.
- Added same-height landing observation for cube jumps. When a jump returns to its takeoff height, the learner proposes a separate candidate with that jump removed; it only keeps the removal if the next attempt proves better progress.
- Kept the broader search across hold lengths, release gaps, paired pulses, and input removal so repeated failures can explore different effective schedules rather than replaying the same one.
- Vertical-velocity bins so the shared learner can tell whether the player is rising or falling and by how much.
- Mode-tagged press intervals. A cube action is not replayed in a ship section.
- Four-tick release after portal transitions, preventing stale holds from carrying into new physics.
- Unseen modes enter learning immediately rather than replaying another mode's wait/jump decisions.
- Ship and wave use a visual safe-lane hint from nearby blocks/hazards; ship/swing use longer thrust/release cycles and wave uses faster direction reversals. Every ship release-gap experiment is fitted before the known death frontier, so a change cannot exist only after the player has already died.
- UFO, ball, and spider get short press/release profiles; robot and cube keep variable-height jump learning.
- Legacy `brain6.txt` is imported to `brain7.txt` with original weights and lessons mapped into the expanded network. `brain6.txt` is not overwritten.
- Compact HUD is enabled by default. It shows only AI mode, progress, attempt, speed, current input state, next object, experiment count, and stall count. Disable Compact AI HUD for full diagnostics.
- Existing per-level `.v3.txt` filenames remain; `GDAI67` stores the mode associated with each saved press interval.

## Use

1. Enable Auto-Retry in Geometry Dash settings.
2. Open a level, pause, and select **AI: LEARN**.
3. Start at 1x speed while diagnosing a difficult section. Higher game speed can make visual timing less reliable.
4. Compact AI HUD is enabled by default. Turn it off in Geode settings for the detailed diagnostics panel.
5. Select **AI: WATCH** to replay the best learned sequence.

## Limitations

The visual controller uses the level's static object list and the player's current vertical motion; it is not a full physics simulator. Same-height jump removal is a hypothesis tested by a real retry, not a guarantee that every same-height jump was unnecessary. The search currently runs on the CPU; it does not include a CUDA/OpenCL GPU backend. Moving objects, complex triggers, dual-player sections, and custom mechanics can still require manual testing or remain difficult. Ship/wave safe-lane steering is a heuristic and should be tested at 1x before using faster speeds. The mod marks AI attempts as test-mode play, so they do not earn normal completion credit.

## License

MIT. See [LICENSE](LICENSE).
