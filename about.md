# GD AI

Watch an AI learn a level by **trial and error**, entirely inside the game. No other programs are needed.

The AI is a trial-and-error learner, not a chatbot. It keeps a best path for each level and a small neural network shared by all levels, which sees only the layout and starts out taught to jump spikes. Each attempt changes something.

## How to use

1. Turn on **Auto-Retry** in the game settings.
2. Open a level in normal mode and pause.
3. Press **AI: OFF** to switch to **LEARN**.
4. Use normal mode: the AI does nothing in practice mode.
5. Pick a speed (1x to 16x) and resume.

## Buttons in the pause menu

- **AI** switches between OFF, LEARN and WATCH
- **Speed** changes how fast the game runs while the AI plays
- **Forget** clears this level's path (shared memory stays)

Attempts played by the AI run in test mode, so they should not give stars or saved progress.

## Limits

- Each level still needs practice
- Moving objects are only seen where they start
- Long or hard levels can take thousands of tries
- Not made for platformer or two-player levels
- Windows, Geometry Dash 2.2091
