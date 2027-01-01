# GD AI 6.0.0

GD AI learns Geometry Dash level paths through repeated in-game attempts. Version 6.0 expands the object vocabulary, estimates the next hazard's timing from player movement, tests increasingly wide press windows, retries promising changes, and can use a Practice Mode checkpoint to focus on the section where progress stopped.

The AI learns from what happens after it presses or waits. Object classes are clues, not a perfect simulation of every trigger or moving object.

## How to use

1. Turn on **Auto-Retry** in Geometry Dash settings.
2. Open a level and pause.
3. Press **AI: OFF** to switch to **LEARN**.
4. Choose a speed (1x to 16x) and resume.
5. After a saved best progress point exists, optional checkpoint assist places a Practice Mode checkpoint about four percentage points earlier. Later deaths can resume there so the AI focuses on the difficult section.
6. Select **AI: WATCH** to replay the learned path from the start.

## Pause menu

- **AI** switches between OFF, LEARN, and WATCH.
- **Speed** changes the game speed while the AI plays.
- **Forget** clears the current level path while keeping shared memory.

Attempts made by the AI are run in test mode and Practice Mode when checkpoint assist is active. They are not intended to award stars or level progress.

## Limits

- The AI needs attempts to learn each level.
- Static object types are classified; moving objects and complex triggers can behave differently during play.
- Checkpoint assist is for classic-mode Practice Mode; it is disabled for platformer mode.
- Dual-player and highly trigger-driven levels may not be learned reliably.
- Windows, Geometry Dash 2.2091, Geode 6.2.1 or later.
