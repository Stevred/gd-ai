# GD AI 6.0.0

A Geode mod that learns Geometry Dash levels through repeated play. Version 6.0 adds a hazard-focused timing search, longer and more varied input tests, object-behavior sensing, and optional Practice Mode checkpoint recovery.

## Install

Build the project with Geode SDK 6.2.1 for Geometry Dash 2.2091, then place `stevred.gd-ai.geode` in the Geometry Dash `geode/mods` folder.

## Build

The GitHub Actions workflow builds the Windows mod. You can also run `geode build` with the Geode SDK installed and `GEODE_SDK` configured.

## Use

1. Turn on **Auto-Retry** in Geometry Dash settings.
2. Open a level and pause.
3. Select **AI: LEARN**.
4. Set the speed and resume.
5. After the AI has found a best progress point, checkpoint-assisted learning places a Practice Mode checkpoint roughly four percentage points earlier. Later attempts resume there and focus on the section that caused the previous death.
6. Select **AI: WATCH** to replay the learned path from the beginning.

Turn off **Checkpoint-assisted learning** in the mod settings to use the original full-level retry behavior.

## Compatibility and notes

- Windows, Geometry Dash 2.2091, Geode 6.2.1 or later.
- The AI operates in test/practice mode and is not intended to award stars or progress.
- It distinguishes solid geometry, hazards, jump pads, gravity/spider pads, jump rings, special orbs, dash rings, movement portals, state portals, and trigger-like objects. This is a set of useful cues, not a full simulation of game physics.
- Checkpoint assist is only enabled for classic-mode Practice Mode; platformer mode is left alone.
- Moving objects, complex triggers, dual-player sections, and non-deterministic mechanics may still require many attempts or may not be learned reliably.
- The v6 neural memory is stored separately as `brain6.txt`. Existing per-level path files keep their names and remain readable.

## License

MIT. See [LICENSE](LICENSE).
