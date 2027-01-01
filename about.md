# GD AI 6.6.0

GD AI learns Geometry Dash levels by replaying candidate input sequences and testing alternatives when progress stops. Version 6.6 prevents the same failed control schedule from looping forever. It hashes the actual press/release timeline, inserts genuine button-up gaps inside long holds, varies timing on every new attempt, uses percentage-based progress instead of elapsed ticks alone, and adds recovery pulses when horizontal progress stalls.

Mod settings:
- **Use Practice Mode checkpoints:** ON enables classic Practice Mode checkpoints near the learned frontier; OFF disables Practice Mode for the AI session and retries from the beginning. The user's previous Practice Mode state is restored when the AI is turned off or the level is quit.
- **Object-aware timing targets:** includes interactive objects as timing cues, not only obstacles.
- **Adaptive hold experiments:** progressively tests longer holds while preventing an unexplored section from holding forever.
- **Anti-stall recovery:** ON detects sustained near-zero horizontal movement and temporarily tests a different two-pulse pattern. Turn it off to disable this override.

The HUD reports the nearest tracked object and estimated arrival in AI ticks, experiment count, duplicate proposals skipped, the current candidate timing, release gaps, and stall recoveries. The per-level save keeps the established `.v3.txt` filenames and appends a `GDAI66` extension after the `GDAI65` compatibility block. Shared neural memory remains in `brain6.txt`. Failed candidates are not blindly retried; every new attempt proposes a different effective control timeline.

Target: Windows, Geometry Dash 2.2091, Geode SDK 6.2.1. The source project requires the Geode SDK to produce the installable `.geode` package.
