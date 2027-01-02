# GD AI v7.0.0 offline benchmark results

These results validate two narrow engineering targets: similarity-kernel runtime and mutation-operator selection in a controlled synthetic environment. They are **not** a measurement of full Geometry Dash level completion time or success rate.

## Sight-reading similarity kernel

| Item | Value |
|---|---|
| Reference | Previous weighted spatial matcher, retained as `Brain::similaritySparseReference` |
| Candidate | Allocation-free occupancy-mask matcher, `Brain::similaritySparse` |
| Data | 2,048 pre-generated sight pairs; 8–29 object placements per pair; same movement mode per pair |
| Workload | 300,000 comparisons per round; five rounds; median runtime |
| Compiler | GCC 14.2.0 |
| Flags | `-std=c++23 -O3 -DNDEBUG -march=native` |
| CPU reported by benchmark host | Intel Xeon Platinum 8573C |

Conservative recorded run:

- Reference matcher: **3.240 seconds**
- Optimized matcher: **0.909 seconds**
- Speedup: **3.564×**
- Runtime reduction: **71.939%**

A later repeat measured 3.843 seconds versus 0.831 seconds (**4.627×**, or 78.387% less time). Because benchmark hosts can be affected by scheduling and cache state, the project quotes the more conservative 3.564× result.

The optimized matcher is checked against the reference matcher in the regression suite across 3,000 randomized sight pairs. This measures the matching kernel itself, not the full `think()` call, game frame rate, or end-to-end level learning.

## Adaptive mutation portfolio

The selector benchmark compares UCB-based mutation selection with round-robin choice over the same pre-generated outcome table:

| Item | Value |
|---|---|
| Seeds | 32 |
| Trials per seed | 1,200 |
| Total choices | 38,400 |
| Synthetic operator success rates | 5%, 7%, 9%, 11%, 48% |
| Adaptive selector | Per-mode UCB portfolio |
| Baseline | Fixed round-robin selection |

Recorded successful choices:

- Adaptive UCB selector: **15,512**
- Round-robin selector: **6,163**
- Relative gain: **2.517×**, or **151.696% more successes**

This demonstrates that the portfolio learns to focus on a consistently more productive mutation family in a stationary synthetic problem. Real Geometry Dash operator success rates are unknown and can change by level, movement mode, target type, and prior route. This benchmark must not be presented as a claim that the mod beats levels 151.7% faster or completes 50% more levels.

## Regression and safety checks

- **52 / 52** standalone C++ regression test functions pass.
- AddressSanitizer test run passes (GCC, `-O0 -fsanitize=address`).
- UndefinedBehaviorSanitizer test run passes (GCC, `-O0 -fsanitize=undefined`).
- The optimized similarity implementation is output-equivalent to the reference implementation within `1e-6` over the randomized test set.
- `mod.json` is byte-for-byte unchanged from the previous v7.0.0 source package.
- ZIP integrity is checked after packaging.

## Reproducing

```sh
g++ -std=c++23 -O2 -Wall -Wextra -Wpedantic tests/search_tests.cpp -o gdai-search-tests
./gdai-search-tests

g++ -std=c++23 -O3 -DNDEBUG -march=native benchmarks/performance_bench.cpp -o gdai-performance-bench
./gdai-performance-bench
```

Sanitizers can be run separately:

```sh
g++ -std=c++23 -O0 -fsanitize=address -fno-omit-frame-pointer tests/search_tests.cpp -o gdai-tests-asan
ASAN_OPTIONS=detect_leaks=1 ./gdai-tests-asan

g++ -std=c++23 -O0 -fsanitize=undefined -fno-omit-frame-pointer tests/search_tests.cpp -o gdai-tests-ubsan
./gdai-tests-ubsan
```

A full Geode SDK build and in-game comparison are still required before making claims about level-learning speed or success rate.
