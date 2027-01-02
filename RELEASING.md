# Release checklist

Use this checklist when publishing a GD AI version on GitHub.

## Before tagging

- [ ] Confirm the release number in `mod.json` and `CMakeLists.txt`.
- [ ] Keep the public `mod.json` description stable unless the project summary intentionally changes.
- [ ] Update `changelog.md` and the version-specific sections of `README.md` / `about.md`.
- [ ] Run the optimized C++23 search tests.
- [ ] Run the Clang UndefinedBehaviorSanitizer tests.
- [ ] Build with the matching Geode SDK on the supported Windows target.
- [ ] Install the resulting `.geode` on the target Geometry Dash version and smoke-test all eight modes, portals, replay, memory load/save, Practice Mode option, and quit/restart handling.
- [ ] Test upgrading from at least the previous release's memory and per-level saves.
- [ ] Record any feature that was not tested; do not describe source-only tests as an in-game validation.

## Git tag

Use a tag prefixed with `v`, for example `v7.0.0`. Create the tag on the exact commit being released and push the tag to GitHub. Avoid reusing a tag after it has been published; make a new patch version for release fixes.

## GitHub release assets

Publish separate assets with clear names:

- **Installable mod:** the `.geode` file built from the tagged commit and matching SDK.
- **Source code:** a ZIP containing the project root (`src/`, `tests/`, `docs/`, `mod.json`, workflow, and documentation).
- **Changelog:** copy the matching version section from `changelog.md` into the release notes.

Do not label the source ZIP as an installable mod. Include target game version, Geode SDK version, known limitations, and the actual validation status in the release description.
