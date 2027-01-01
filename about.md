# GD AI 6.1.0

GD AI learns Geometry Dash paths through repeated test attempts. Version 6.1 fixes candidate replay so timing changes are executed, targets solid blocks as well as hazards, explores uncertain sections more actively, and prevents endless neural-network holds in unexplored areas.

The **Use Practice Mode checkpoints** setting controls retries:
- **ON:** classic levels use Practice Mode and a checkpoint near the last known frontier.
- **OFF:** Practice Mode is disabled during learning and every death restarts from the beginning. The AI restores the Practice Mode state that was active before it started when switched off or when leaving the level.

The mod uses Geode SDK 6.2.1 and Geometry Dash 2.2091. Platformer levels use full-start learning because their checkpoint system is separate from classic-mode checkpoint tracking.
