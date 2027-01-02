# Contributing to GD AI

Thanks for helping improve GD AI. The project is a learning mod: changes to perception, input control, timing, memory, or save formats can affect every attempt, so correctness and replay safety matter more than adding a large number of settings.

## Before opening an issue or pull request

1. Search existing issues for the same bug/feature.
2. State the exact mod version, Geometry Dash version, Geode version, Windows version, and movement mode/level type involved.
3. For replay problems, include whether the failure reproduces at 1× speed, whether the same input schedule is replayed, and the first `DRIFT @tick` line if Replay verification is enabled.
4. Remove personal file paths, usernames, tokens, or unrelated private information from logs before posting them.
5. Do not share entire save folders publicly. A small affected test save or a shortened log is usually enough.

## Development environment

- C++23 compiler.
- Matching Geode SDK 6.2.1 for the target Windows build.
- Geometry Dash 2.2091 for in-game validation.

Set `GEODE_SDK` to the SDK directory and use `geode build` from the repository root.

## Run the standalone tests

```sh
clang++ -std=c++23 -O2 -Wall -Wextra -Wpedantic tests/search_tests.cpp -o gdai-search-tests
./gdai-search-tests
```

Run the undefined-behavior sanitizer suite as well:

```sh
clang++ -std=c++23 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer tests/search_tests.cpp -o gdai-search-tests-sanitized
ASAN_OPTIONS=detect_leaks=1 ./gdai-search-tests-sanitized
```

## Change guidelines

- Preserve the existing `mod.json` description unless a maintainers' decision explicitly changes the public project summary.
- Keep old save readers working when adding a save extension. New optional sections should have a unique magic string and version number.
- Do not let unverified candidate paths overwrite the accepted best route.
- Keep fuzzy memory retrieval and training sampling bounded; avoid a full memory scan on every physics tick.
- Separate evidence quality from model confidence. A failed attempt can be useful training data, but should not become an unquestioned proven action.
- Tag new button intervals with the correct movement mode and test portal transitions/release gaps.
- Add regression tests for timing, memory, save/load, and any newly changed decision rule.
- Document limitations and CPU/GPU behaviour accurately. Do not claim GPU acceleration unless a working and tested backend is included.
- Do not make a release claim based solely on standalone tests. The matching Geode build and an in-game smoke test are separate validation steps.

## Pull request checklist

- [ ] The standalone C++23 tests pass.
- [ ] The sanitizer tests pass.
- [ ] New logic has a regression test.
- [ ] Save compatibility has been considered and tested.
- [ ] The `mod.json` description has not changed unintentionally.
- [ ] README, engine documentation, and changelog match the implementation.
- [ ] Geode build/game test status is stated honestly.

## Performance benchmarks

Run the offline microbenchmarks before changing the sight-reading matcher or candidate selector:

```sh
g++ -std=c++23 -O3 -DNDEBUG -march=native benchmarks/performance_bench.cpp -o gdai-performance-bench
./gdai-performance-bench
```

The similarity benchmark compares the optimized matcher with a retained reference implementation. The mutation portfolio benchmark uses explicitly documented synthetic reward rates; do not describe it as a Geometry Dash level-completion benchmark. Any performance claim in a release note should include the measured workload, compiler/flags, and whether it is an in-game result or an offline microbenchmark.
