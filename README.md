# GD AI 6.1.0

A Geode mod that learns Geometry Dash levels through repeated play. Version 6.1 fixes candidate replay so edited timings are actually executed, detects solid blocks as well as hazards, adds active exploration and bounded neural holds, and makes Practice Mode use an explicit ON/OFF setting.

## Install

Build the project with Geode SDK 6.2.1 for Geometry Dash 2.2091, then place `stevred.gd-ai.geode` in the Geometry Dash `geode/mods` folder.

## Build

The GitHub Actions workflow builds the Windows mod. You can also run `geode build` with the Geode SDK installed and `GEODE_SDK` configured.

## Use

1. Turn on **Auto-Retry** in Geometry Dash settings.
2. Open a level and pause.
3. Select **AI: LEARN**.
4. Set the speed and resume.
5. In the mod settings, choose **Use Practice Mode checkpoints**:
   - **ON:** the AI enables Practice Mode in classic levels and places a checkpoint roughly four percentage points before its best progress. It then retries the difficult section.
   - **OFF:** the AI disables Practice Mode for its learning session and starts each attempt from the beginning.
6. Select **AI: WATCH** to replay the learned path from the beginning.

## Compatibility and notes

- Windows, Geometry Dash 2.2091, Geode 6.2.1 or later.
- The AI operates in test/practice mode and is not intended to award stars or progress.
- It distinguishes solid geometry, hazards, jump pads, gravity/spider pads, jump rings, special orbs, dash rings, movement portals, state portals, and trigger-like objects. This is a set of useful cues, not a full simulation of game physics.
- Checkpoint assist is only enabled for classic-mode Practice Mode; platformer levels use full-start learning so platformer checkpoints cannot corrupt the classic AI tick counter.
- If an unexplored section repeatedly requests a continuous hold, the AI imposes a short release interval before exploring again. Learned path holds are not changed.
- Moving objects, complex triggers, dual-player sections, and non-deterministic mechanics may still require many attempts or may not be learned reliably.
- The v6 neural memory is stored separately as `brain6.txt`. Existing per-level path files keep their names and remain readable.

## License

MIT. See [LICENSE](LICENSE).
