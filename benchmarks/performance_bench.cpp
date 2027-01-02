#include "../src/Search.hpp"
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using namespace gdai;
using Clock = std::chrono::steady_clock;

struct Pair {
    Sight a;
    Sight b;
    Brain::ActiveFeatures aa;
    Brain::ActiveFeatures bb;
};

static std::vector<Pair> makeSamples(size_t count, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<Pair> samples;
    samples.reserve(count);
    for (size_t n = 0; n < count; ++n) {
        Pair p;
        int mode = static_cast<int>(rng() % MODE_COUNT);
        p.a.setMotion(mode, static_cast<float>(static_cast<int>(rng() % 41) - 20));
        p.b.setMotion(mode, static_cast<float>(static_cast<int>(rng() % 41) - 20));
        p.a.v[CELLS] = p.b.v[CELLS] = static_cast<uint8_t>(rng() & 1u);
        bool flight = mode == Ship || mode == Ufo || mode == Wave || mode == Swing;
        p.a.v[CELLS + 2] = p.b.v[CELLS + 2] = static_cast<uint8_t>(flight);
        int objects = 8 + static_cast<int>(rng() % 22);
        for (int i = 0; i < objects; ++i) {
            int col = static_cast<int>(rng() % GRID_W);
            int row = static_cast<int>(rng() % GRID_H);
            int shiftedCol = std::clamp(col + static_cast<int>(rng() % 3) - 1, 0, GRID_W - 1);
            int shiftedRow = std::clamp(row + static_cast<int>(rng() % 3) - 1, 0, GRID_H - 1);
            int kind = static_cast<int>(rng() % OBJECT_KINDS);
            p.a.v[(row * GRID_W + col) * OBJECT_KINDS + kind] = 1;
            p.b.v[(shiftedRow * GRID_W + shiftedCol) * OBJECT_KINDS + kind] = 1;
        }
        p.aa = Brain::activeFeatures(p.a);
        p.bb = Brain::activeFeatures(p.b);
        samples.push_back(std::move(p));
    }
    return samples;
}

static double runSimilarity(std::vector<Pair> const& samples, bool optimized, size_t repeats) {
    volatile double sink = 0.0;
    auto start = Clock::now();
    for (size_t i = 0; i < repeats; ++i) {
        auto const& p = samples[i % samples.size()];
        float value = optimized
            ? Brain::similaritySparse(p.a, p.b, p.aa, p.bb)
            : Brain::similaritySparseReference(p.a, p.b, p.aa, p.bb);
        sink = sink + value;
    }
    auto elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    if (sink < -1.0) std::cerr << "unreachable " << sink << '\n';
    return elapsed;
}

static std::pair<uint64_t, uint64_t> runBanditPortfolio(int seeds, int trials) {
    static constexpr std::array<double, 5> rates = {0.05, 0.07, 0.09, 0.11, 0.48};
    uint64_t adaptive = 0, roundRobin = 0;
    for (int seed = 1; seed <= seeds; ++seed) {
        std::mt19937 environment(static_cast<uint32_t>(seed * 917u));
        std::mt19937 selection(static_cast<uint32_t>(seed));
        std::vector<std::array<uint8_t, 5>> outcomes(static_cast<size_t>(trials));
        for (int t = 0; t < trials; ++t) {
            for (int arm = 0; arm < 5; ++arm) {
                std::bernoulli_distribution succeeds(rates[arm]);
                outcomes[static_cast<size_t>(t)][arm] = static_cast<uint8_t>(succeeds(environment));
            }
        }
        MutationBandit bandit;
        for (int t = 0; t < trials; ++t) {
            int arm = bandit.choose(Cube, selection, 5);
            uint8_t reward = outcomes[static_cast<size_t>(t)][arm];
            adaptive += reward;
            bandit.observe(Cube, arm, reward ? 1.0 : 0.0);
            roundRobin += outcomes[static_cast<size_t>(t)][static_cast<size_t>(t % 5)];
        }
    }
    return {adaptive, roundRobin};
}

int main() {
    auto samples = makeSamples(2048, 0x7A1B2027u);
    constexpr size_t REPEATS = 300000;
    std::array<double, 5> referenceTimes{}, optimizedTimes{};
    for (size_t round = 0; round < referenceTimes.size(); ++round) {
        // Alternate order to reduce systematic warm-up/cache bias.
        if ((round & 1u) == 0) {
            referenceTimes[round] = runSimilarity(samples, false, REPEATS);
            optimizedTimes[round] = runSimilarity(samples, true, REPEATS);
        } else {
            optimizedTimes[round] = runSimilarity(samples, true, REPEATS);
            referenceTimes[round] = runSimilarity(samples, false, REPEATS);
        }
    }
    auto median = [](std::array<double, 5> v) {
        std::sort(v.begin(), v.end());
        return v[2];
    };
    double oldTime = median(referenceTimes);
    double newTime = median(optimizedTimes);
    auto [adaptive, roundRobin] = runBanditPortfolio(32, 1200);
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Sight matcher reference: " << oldTime << " s\n";
    std::cout << "Sight matcher optimized: " << newTime << " s\n";
    std::cout << "Sight matcher speedup: " << oldTime / newTime << "x ("
              << (1.0 - newTime / oldTime) * 100.0 << "% less time)\n";
    std::cout << "Mutation portfolio successes (UCB): " << adaptive << "\n";
    std::cout << "Mutation portfolio successes (round-robin): " << roundRobin << "\n";
    std::cout << "Mutation portfolio gain: " << static_cast<double>(adaptive) / roundRobin
              << "x (" << (static_cast<double>(adaptive) / roundRobin - 1.0) * 100.0 << "% more successes)\n";
}
