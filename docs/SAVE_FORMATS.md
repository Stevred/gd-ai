# GD AI save formats

This document describes the append-only text save extensions currently read and written by GD AI v7.0.1. It is intended for contributors debugging migration or persistence problems. Players should normally leave these files untouched and back them up before upgrading.

## Shared brain: `brain8.txt`

The shared brain file is stored in the Geode save directory and is reused across levels. Its base section contains the neural weights followed by action-labelled lesson records. Each lesson stores the active feature indices and ends with `-1`.

Optional metadata follows the base records. Readers tolerate older files that do not contain the newer sections.

| Marker | Version | Contents |
|---|---:|---|
| `GDAIBRAIN8` | 1 | Confirmed/proven state keys and the shared random-generator state. |
| `GDAIBRAIN9` | 1 | Pending training-update count and per-action lesson evidence-strength arrays. |
| `GDAIBRAIN10` | 1 | Per-action lesson-priority arrays used by hard-example replay and memory replacement. |
| `GDAIBRAIN11` | 1 | Adam optimizer update count, first/second-moment bias-correction powers, and paired first/second-moment values for every neural parameter. |

### Brain migration and validation

- A brain file without `GDAIBRAIN11` still loads its weights and lessons; the optimizer starts from a clean state because older files did not contain its moments.
- Optimizer moments are restored only when the marker version, parameter count, bias-correction powers, and every stored moment pass validation. Invalid optimizer metadata is ignored rather than being allowed to corrupt the neural weights.
- New floating-point data is written using `max_digits10` precision so a save/load round trip preserves `float` values.
- The current reader limits lesson counts and validates saved network weights. Keep a backup of the complete Geode save directory before experimenting with hand-edited files.

## Per-level route save

Each level has its own route/search file. The base section stores best progress tick, beaten state, accepted press intervals, tried candidate fingerprints, stuck count, and the timing-search anchor/target.

| Marker | Version | Contents |
|---|---:|---|
| `GDAI65` | 1 | Experiment counters, target kind, legacy retry metadata, and compatibility press lists. |
| `GDAI66` | 1 | Current candidate metadata, stall-recovery count, and explicit release windows. |
| `GDAI67` | 1 | Movement-mode tag for each saved press plus frontier mode and target-mode metadata. |
| `GDAI68` | 1 | Whether successful-timing refinement is active, its centre/cursor, and the movement mode being refined. |
| `GDAI69` | 1 | Consecutive verified baseline replay-drift count. After two verified divergences, the next attempt may resume controlled search; a stable replay clears the count. |
| `GDAI70` | 1 | Per-movement-mode mutation portfolio attempt counts and accumulated trusted progress rewards for six experiment families. |

Intervals are checked for non-negative starts, positive bounded lengths, and end-tick overflow. A corrupt route save is reset for that level; the shared brain file is separate.

## Optional replay trace

When Replay verification is enabled, the mod stores a per-level `.trace` file with marker `GDAITRACE1`. It records the accepted route fingerprint and sampled player tick, position, vertical velocity, movement mode, grounded state, and input state. The comparison detects the first sampled divergence and an early-terminated replay. A drifted baseline attempt is quarantined from memory/training and route acceptance; after two consecutive drifts, the search can try a new candidate. The trace is diagnostic evidence; it does not change player input or guarantee deterministic game physics.

## Compatibility policy

New metadata must use a unique marker and explicit version. Do not reorder or reinterpret existing base fields. Older readers should be able to ignore new trailing sections, and new readers should continue accepting older files that end before the latest marker. Any change to a saved field should include migration and round-trip regression tests.


## `brain7.txt` to `brain8.txt` migration

The learning-trust correction reads `brain7.txt` once when `brain8.txt` does not exist. It keeps the old observation records, downgrades their old trust markers, resets the old neural weights and optimizer, then re-teaches the built-in spike examples. The new file is written as `brain8.txt`; `brain7.txt` is never overwritten. Per-level route files are unchanged.
