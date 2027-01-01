# GD AI 6.5.0

GD AI learns Geometry Dash levels by replaying candidate input sequences and testing alternatives when progress stops. Version 6.5 adds true duplicate-candidate filtering, object-aware timing estimates for blocks/hazards/pads/rings, adaptive hold experiments with enforced release windows, and persistent retry state.

Mod settings:
- **Use Practice Mode checkpoints:** ON enables classic Practice Mode checkpoints near the learned frontier; OFF disables Practice Mode for the AI session and retries from the beginning. The user's previous Practice Mode state is restored when the AI is turned off or the level is quit.
- **Object-aware timing targets:** includes interactive objects as timing cues, not only obstacles.
- **Adaptive hold experiments:** progressively tests longer holds while preventing an unexplored section from holding forever.

The HUD reports the nearest tracked object and estimated arrival in AI ticks, experiment count, and duplicate proposals skipped. The per-level save keeps the established `.v3.txt` filenames and adds a compatible `GDAI65` extension. Shared neural memory remains in `brain6.txt`.

Target: Windows, Geometry Dash 2.2091, Geode SDK 6.2.1. The source project requires the Geode SDK to produce the installable `.geode` package.
