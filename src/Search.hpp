// GD AI 7.0.0 learning engine: each input is tied to a player mode, and continuous flight modes use visual lane cues.
// A level is learned as a sequence of button intervals. When progress stalls,
// the search concentrates on the last known hazard instead of blindly changing
// a random point in the whole run.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <deque>
#include <cstdint>
#include <istream>
#include <iterator>
#include <iomanip>
#include <limits>
#include <map>
#include <ostream>
#include <random>
#include <set>
#include <unordered_map>
#include <vector>

namespace gdai {

constexpr int GRID_W = 12;
constexpr int GRID_H = 7;
constexpr int OBJECT_KINDS = 10; // distinct collision, pad, orb, dash, and portal behaviors
constexpr int CELLS = GRID_W * GRID_H * OBJECT_KINDS;
constexpr int PLAYER_INPUTS = 6;
constexpr int MODE_COUNT = 8; // cube, ship, ball, ufo, wave, robot, spider, swing
constexpr int VELOCITY_BINS = 4;
constexpr int LEGACY_INPUTS = CELLS + PLAYER_INPUTS;
constexpr int MODE_FEATURE_BASE = LEGACY_INPUTS;
constexpr int VELOCITY_FEATURE_BASE = MODE_FEATURE_BASE + MODE_COUNT;
constexpr int INPUTS = VELOCITY_FEATURE_BASE + VELOCITY_BINS;
constexpr int HIDDEN = 32;


enum ControlMode : int {
    Cube = 0, Ship = 1, Ball = 2, Ufo = 3,
    Wave = 4, Robot = 5, Spider = 6, Swing = 7
};

// Decision cadence tightens as the nearest predicted interaction approaches.
// This reduces needless per-tick inference in safe stretches while avoiding
// coarse four-tick decisions immediately before a timing-critical obstacle.
inline int decisionCadence(int mode, int ticksToTarget) {
    mode = std::clamp(mode, 0, MODE_COUNT - 1);
    if (mode == Ship || mode == Wave) {
        if (ticksToTarget >= 0 && ticksToTarget <= 24) return 1;
        return 2;
    }
    if (mode == Swing) {
        if (ticksToTarget >= 0 && ticksToTarget <= 24) return 1;
        return 2;
    }
    if (mode == Ball || mode == Ufo || mode == Spider) {
        if (ticksToTarget >= 0 && ticksToTarget <= 16) return 1;
        if (ticksToTarget >= 0 && ticksToTarget <= 48) return 2;
        return 4;
    }
    if (ticksToTarget >= 0 && ticksToTarget <= 24) return 1;
    if (ticksToTarget >= 0 && ticksToTarget <= 72) return 2;
    return 4;
}


struct Sight {
    std::array<uint8_t, INPUTS> v{};
    // Runtime-only position. It is intentionally not part of the neural input or
    // the saved lesson key; it is used to estimate how many ticks remain to a hazard.
    float worldX = 0.f;
    float worldY = 0.f;
    bool positionKnown = false;
    float verticalVelocity = 0.f; // positive means rising relative to gravity

    void setMotion(int mode, float velocity) {
        mode = std::clamp(mode, 0, MODE_COUNT - 1);
        for (int i = 0; i < MODE_COUNT; ++i) v[MODE_FEATURE_BASE + i] = 0;
        v[MODE_FEATURE_BASE + mode] = 1;
        verticalVelocity = std::clamp(velocity, -40.f, 40.f);
        for (int i = 0; i < VELOCITY_BINS; ++i) v[VELOCITY_FEATURE_BASE + i] = 0;
        int bin = verticalVelocity < -5.f ? 0
            : verticalVelocity < -0.8f ? 1
            : verticalVelocity > 5.f ? 3 : 2;
        v[VELOCITY_FEATURE_BASE + bin] = 1;
    }

    int modeId() const {
        for (int i = 0; i < MODE_COUNT; ++i)
            if (v[MODE_FEATURE_BASE + i]) return i;
        return Cube;
    }

    // Short-horizon lane planner for modes with continuous vertical control.
    // It scores every row across six future object columns, then uses dynamic
    // programming to choose a reachable path rather than greedily selecting
    // the locally emptiest row. The first step of that path becomes the input
    // hint; velocity is used only when the visible corridor is clear.
    int flightHint() const {
        std::array<std::array<float, GRID_H>, 6> risk{};
        bool found = false;
        for (int col = 0; col < 6; ++col) {
            for (int row = 0; row < GRID_H; ++row) {
                int base = (row * GRID_W + col) * OBJECT_KINDS;
                float cellRisk = 0.f;
                if (v[base + 1]) cellRisk += 5.f;       // lethal hazard
                if (v[base]) cellRisk += 2.7f;         // solid geometry
                if (v[base + 2] || v[base + 3]) cellRisk += 0.45f;
                if (v[base + 4] || v[base + 5]) cellRisk += 0.65f;
                if (v[base + 6]) cellRisk += 0.5f;
                if (cellRisk > 0.f) {
                    found = true;
                    risk[col][row] += cellRisk / (1.f + 0.24f * col);
                    // Give the player some clearance around sharp collision
                    // geometry instead of threading directly along its edge.
                    if (row > 0) risk[col][row - 1] += cellRisk * 0.22f;
                    if (row + 1 < GRID_H) risk[col][row + 1] += cellRisk * 0.22f;
                }
            }
        }
        if (found) {
            constexpr float infinity = std::numeric_limits<float>::max() / 4.f;
            std::array<std::array<float, GRID_H>, 6> cost{};
            std::array<std::array<int, GRID_H>, 6> parent{};
            float movementPenalty = modeId() == Wave ? 0.16f
                : modeId() == Ship ? 0.38f : 0.44f;
            for (int col = 0; col < 6; ++col) {
                for (int row = 0; row < GRID_H; ++row) {
                    float bestPrevious = infinity;
                    int bestRow = row;
                    if (col == 0) {
                        bestPrevious = std::abs(row - 3) * movementPenalty;
                    } else {
                        for (int previous = 0; previous < GRID_H; ++previous) {
                            float candidate = cost[col - 1][previous]
                                + std::abs(row - previous) * movementPenalty;
                            if (candidate < bestPrevious) {
                                bestPrevious = candidate;
                                bestRow = previous;
                            }
                        }
                    }
                    // Penalize hugging the top/bottom edge; it leaves fewer
                    // recovery options if the next sight sample changes.
                    float edgePenalty = (row == 0 || row == GRID_H - 1) ? 0.8f : 0.f;
                    cost[col][row] = risk[col][row] + bestPrevious + edgePenalty;
                    parent[col][row] = bestRow;
                }
            }
            int row = 3;
            for (int candidate = 0; candidate < GRID_H; ++candidate)
                if (cost[5][candidate] < cost[5][row]) row = candidate;
            std::array<int, 6> path{};
            for (int col = 5; col >= 0; --col) {
                path[col] = row;
                if (col > 0) row = parent[col][row];
            }
            int destination = path[0] == 3 ? path[1] : path[0];
            if (destination >= 4) return 1;
            if (destination <= 2) return -1;
            return 0;
        }
        if (verticalVelocity < -0.8f) return 1;
        if (verticalVelocity > 0.8f) return -1;
        return 0;
    }

    void add(float dx, float dy, int kind) {
        if (kind < 0 || kind >= OBJECT_KINDS) return;
        int col = static_cast<int>((dx + 10.f) / 20.f);
        int row = static_cast<int>((dy + 105.f) / 30.f);
        if (dx >= -10.f && col >= 0 && col < GRID_W && row >= 0 && row < GRID_H)
            v[(row * GRID_W + col) * OBJECT_KINDS + kind] = 1;
    }

    bool ground() const { return v[CELLS] != 0; }
    bool flying() const { return v[CELLS + 2] != 0; }

    struct Target {
        float dx = -1.f;
        int kind = -1;
        int column = -1;
        int row = -1;
    };

    // Find the closest gameplay object in the visible grid. The first seven
    // classes are useful timing targets: solids/hazards and objects that react
    // to player input (pads, rings, and dash rings). Portals are observed by the
    // neural input but are not treated as click targets because they activate
    // on contact without a jump press.
    Target nearestTarget(bool includeInteractive = true) const {
        int nearestCol = GRID_W;
        int nearestKind = -1;
        int nearestRow = -1;
        int nearestPriority = 100;
        int maxKind = includeInteractive ? 7 : 2;
        for (int col = 0; col < GRID_W; ++col) {
            for (int row = 0; row < GRID_H; ++row) {
                int base = (row * GRID_W + col) * OBJECT_KINDS;
                for (int kind = 0; kind < maxKind; ++kind) {
                    if (!v[base + kind]) continue;
                    int priority = kind <= 1 ? kind : 10 + kind;
                    if (col < nearestCol || (col == nearestCol && priority < nearestPriority)) {
                        nearestCol = col;
                        nearestKind = kind;
                        nearestRow = row;
                        nearestPriority = priority;
                    }
                }
            }
            if (nearestCol == col) break;
        }
        if (nearestKind < 0) return {};
        return {std::max(0.f, nearestCol * 20.f - 2.f), nearestKind,
            nearestCol, nearestRow};
    }

    // Compatibility helper used by older tests/tools: only lethal or solid
    // geometry is considered an obstacle.
    float nearestHazardDx() const {
        return nearestTarget(false).dx;
    }
};

// One shared network learns what layouts tend to require. The 6.0 input
// shape is stored in brain6.txt so an older brain4.txt is never overwritten.
struct Brain {
    struct Recall {
        bool found = false;
        float pressProbability = 0.5f;
        float confidence = 0.f;
    };
    using StateKey = std::array<uint8_t, INPUTS>;
    struct StateKeyHash {
        size_t operator()(StateKey const& key) const noexcept {
            // FNV-1a over the compact binary sight. This avoids repeated
            // lexicographic comparisons of a large feature array on every
            // exact-memory lookup while preserving full-key equality checks.
            uint64_t hash = 14695981039346656037ULL;
            for (uint8_t value : key) {
                hash ^= value;
                hash *= 1099511628211ULL;
            }
            return static_cast<size_t>(hash ^ (hash >> 32));
        }
    };

    std::vector<float> w = std::vector<float>((INPUTS + 2) * HIDDEN + 1);
    std::vector<Sight> lessons[2]; // 0: wait, 1: press
    using ActiveFeatures = std::vector<uint16_t>;
    // Sparse feature lists avoid rescanning the full 858-channel sight for
    // every fuzzy candidate. They are rebuilt from lessons when needed.
    std::vector<ActiveFeatures> lessonActive[2];
    // Evidence is kept beside each lesson: 1 = observed on a failed run,
    // 4 = supported by a run that improved the accepted route or completed it.
    // Proven examples are protected from low-quality random memory eviction.
    std::vector<uint8_t> lessonStrength[2];
    // Quantized replay priority (1..255). Hard-to-predict lessons are sampled
    // more often, while evidence strength remains a separate trust signal.
    std::vector<uint8_t> lessonPriority[2];
    std::unordered_map<StateKey, bool, StateKeyHash> known;
    std::set<StateKey> confirmed;
    std::unordered_map<uint32_t, std::vector<size_t>> bucketIndex[2];
    std::vector<size_t> recent[2];
    // Only decisions backed by a genuinely useful route (or the built-in
    // spike teaching examples) may train the neural network. Failed-run
    // observations stay available for later confirmation, but cannot teach
    // the AI to repeat a lucky random input.
    std::vector<size_t> trustedIndices[2];
    std::mt19937 rng{1};
    int pendingStudyUpdates = 0;
    uint64_t optimizerStep = 0;
    std::vector<float> adamM, adamV;
    float beta1Power = 1.f, beta2Power = 1.f;
    bool fuzzyRecallEnabled = true;

    // Runtime recall telemetry (not persisted; rebuilt from the saved lessons).
    uint64_t exactRecallHits = 0;
    uint64_t fuzzyRecallHits = 0;
    uint64_t recallMisses = 0;
    float lastRecallConfidence = 0.f;
    int lastRecallKind = 0; // 0 none, 1 fuzzy match, 2 exact proven match
    uint64_t fuzzyCacheHits = 0;
    mutable std::unordered_map<StateKey, Recall, StateKeyHash> fuzzyRecallCache;
    mutable std::deque<StateKey> fuzzyRecallCacheOrder;
    static constexpr size_t MAX_FUZZY_CACHE = 512;

    Brain() {
        known.reserve(12000);
        for (auto& x : w)
            x = std::uniform_real_distribution<float>(-0.1f, 0.1f)(rng);
    }

    size_t size() const { return lessons[0].size() + lessons[1].size(); }
    size_t confirmedSize() const { return confirmed.size(); }
    float recallConfidence() const { return lastRecallConfidence; }
    int recallKind() const { return lastRecallKind; }
    int pendingStudy() const { return pendingStudyUpdates; }
    uint64_t optimizerUpdates() const { return optimizerStep; }
    void setFuzzyRecallEnabled(bool enabled) { fuzzyRecallEnabled = enabled; }

    static uint32_t memoryBucket(Sight const& s, int distanceOffset = 0) {
        // Coarse index: a mode/state/target neighbourhood. The following
        // similarity score distinguishes layouts inside this bucket.
        auto target = s.nearestTarget(true);
        int targetGroup = 7;
        if (target.kind == 0) targetGroup = 0;              // solid geometry
        else if (target.kind == 1) targetGroup = 1;         // hazards
        else if (target.kind == 2 || target.kind == 3) targetGroup = 2;
        else if (target.kind == 4 || target.kind == 5) targetGroup = 3;
        else if (target.kind == 6) targetGroup = 4;
        int distance = target.kind < 0 ? 7
            : std::clamp(static_cast<int>(target.dx / 40.f) + distanceOffset, 0, 7);
        int rowGroup = target.row < 0 ? 3 : std::clamp(target.row / 2, 0, 3);
        int velocity = 0;
        for (int i = 0; i < VELOCITY_BINS; ++i)
            if (s.v[VELOCITY_FEATURE_BASE + i]) { velocity = i; break; }
        uint32_t key = static_cast<uint32_t>(s.modeId());
        key |= static_cast<uint32_t>(s.ground()) << 3;
        key |= static_cast<uint32_t>(s.v[CELLS + 1] != 0) << 4;
        key |= static_cast<uint32_t>(s.flying()) << 5;
        key |= static_cast<uint32_t>(velocity) << 6;
        key |= static_cast<uint32_t>(targetGroup) << 8;
        key |= static_cast<uint32_t>(distance) << 11;
        key |= static_cast<uint32_t>(rowGroup) << 14;
        return key;
    }

    static float featureWeight(int index) {
        if (index < CELLS) {
            int cell = index / OBJECT_KINDS;
            int col = cell % GRID_W;
            int kind = index % OBJECT_KINDS;
            float weight = col < 3 ? 2.4f : (col < 6 ? 1.6f : 1.f);
            if (kind == 0 || kind == 1) weight *= 1.25f;
            return weight;
        }
        return index < LEGACY_INPUTS ? 2.2f : 2.5f;
    }

    static ActiveFeatures activeFeatures(Sight const& sight) {
        ActiveFeatures active;
        active.reserve(48);
        for (int i = 0; i < INPUTS; ++i)
            if (sight.v[i]) active.push_back(static_cast<uint16_t>(i));
        return active;
    }

    static float similarityReference(Sight const& a, Sight const& b) {
        return similaritySparseReference(a, b, activeFeatures(a), activeFeatures(b));
    }

    static float similaritySparseReference(Sight const& a, Sight const& b,
                                  ActiveFeatures const& activeA,
                                  ActiveFeatures const& activeB) {
        // Never transfer a control decision across movement modes or across
        // grounded/flying states. Those transitions change the meaning of the
        // same button and are more important than a geometrically similar grid.
        if (a.modeId() != b.modeId() || a.ground() != b.ground()
            || a.flying() != b.flying()) return 0.f;

        float weightA = 0.f, weightB = 0.f, intersection = 0.f;
        for (uint16_t i : activeA) weightA += featureWeight(i);
        for (uint16_t i : activeB) weightB += featureWeight(i);

        // Object positions are quantized into grid cells. A one-cell shift in
        // the player's view should not make a familiar pattern look completely
        // new, but a shifted object must not be counted more than once. Sparse
        // feature lists keep this matching proportional to visible objects,
        // rather than the full feature-grid size.
        std::vector<uint16_t> matched;
        matched.reserve(std::min<size_t>(activeA.size(), 32));
        for (uint16_t raw : activeA) {
            int i = raw;
            if (i >= CELLS) break; // feature list is sorted
            int cell = i / OBJECT_KINDS;
            int row = cell / GRID_W;
            int col = cell % GRID_W;
            int kind = i % OBJECT_KINDS;
            int best = -1;
            float bestScore = 0.f;
            for (int dy = -1; dy <= 1; ++dy) {
                int candidateRow = row + dy;
                if (candidateRow < 0 || candidateRow >= GRID_H) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    int candidateCol = col + dx;
                    if (candidateCol < 0 || candidateCol >= GRID_W) continue;
                    int candidate = (candidateRow * GRID_W + candidateCol) * OBJECT_KINDS + kind;
                    if (!std::binary_search(activeB.begin(), activeB.end(),
                            static_cast<uint16_t>(candidate))
                        || std::find(matched.begin(), matched.end(), candidate) != matched.end())
                        continue;
                    float distance = static_cast<float>(std::abs(dx) + std::abs(dy));
                    float proximity = distance == 0.f ? 1.f
                        : distance == 1.f ? 0.78f : 0.58f;
                    float score = proximity * std::min(featureWeight(i), featureWeight(candidate));
                    if (score > bestScore) { bestScore = score; best = candidate; }
                }
            }
            if (best >= 0) {
                matched.push_back(static_cast<uint16_t>(best));
                intersection += bestScore;
            }
        }

        // Player-state, mode, velocity and legacy features remain exact-match
        // features. Their semantics should not be spatially shifted.
        for (uint16_t raw : activeA) {
            if (raw < CELLS) continue;
            if (std::binary_search(activeB.begin(), activeB.end(), raw))
                intersection += featureWeight(raw);
        }

        float unionWeight = weightA + weightB - intersection;
        return unionWeight > 0.f ? std::clamp(intersection / unionWeight, 0.f, 1.f) : 1.f;
    }


    // Allocation-free equivalent of the reference matcher. The previous
    // implementation performed binary searches and a linear duplicate scan
    // for every neighbouring cell. A compact occupancy mask makes each of
    // those checks a few integer operations, which matters because sight-reading
    // may compare hundreds of memories in one game tick.
    static float similarity(Sight const& a, Sight const& b) {
        return similaritySparse(a, b, activeFeatures(a), activeFeatures(b));
    }

    static float similaritySparse(Sight const& a, Sight const& b,
                                  ActiveFeatures const& activeA,
                                  ActiveFeatures const& activeB) {
        if (a.modeId() != b.modeId() || a.ground() != b.ground()
            || a.flying() != b.flying()) return 0.f;

        constexpr size_t WORDS = (CELLS + 63) / 64;
        std::array<uint64_t, WORDS> occupiedB{};
        std::array<uint64_t, WORDS> matchedB{};
        for (uint16_t raw : activeB) {
            if (raw >= CELLS) break;
            occupiedB[raw >> 6] |= uint64_t{1} << (raw & 63);
        }

        float weightA = 0.f, weightB = 0.f, intersection = 0.f;
        for (uint16_t raw : activeA) weightA += featureWeight(raw);
        for (uint16_t raw : activeB) weightB += featureWeight(raw);

        for (uint16_t raw : activeA) {
            if (raw >= CELLS) break;
            int i = raw;
            int cell = i / OBJECT_KINDS;
            int row = cell / GRID_W;
            int col = cell % GRID_W;
            int kind = i % OBJECT_KINDS;
            int best = -1;
            float bestScore = 0.f;
            for (int dy = -1; dy <= 1; ++dy) {
                int candidateRow = row + dy;
                if (candidateRow < 0 || candidateRow >= GRID_H) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    int candidateCol = col + dx;
                    if (candidateCol < 0 || candidateCol >= GRID_W) continue;
                    int candidate = (candidateRow * GRID_W + candidateCol) * OBJECT_KINDS + kind;
                    uint64_t bit = uint64_t{1} << (candidate & 63);
                    size_t word = static_cast<size_t>(candidate) >> 6;
                    if ((occupiedB[word] & bit) == 0 || (matchedB[word] & bit) != 0)
                        continue;
                    int distance = std::abs(dx) + std::abs(dy);
                    float proximity = distance == 0 ? 1.f : distance == 1 ? 0.78f : 0.58f;
                    float score = proximity * std::min(featureWeight(i), featureWeight(candidate));
                    if (score > bestScore) { bestScore = score; best = candidate; }
                }
            }
            if (best >= 0) {
                matchedB[static_cast<size_t>(best) >> 6] |= uint64_t{1} << (best & 63);
                intersection += bestScore;
            }
        }

        for (uint16_t raw : activeA) {
            if (raw < CELLS) continue;
            if (std::binary_search(activeB.begin(), activeB.end(), raw))
                intersection += featureWeight(raw);
        }
        float unionWeight = weightA + weightB - intersection;
        return unionWeight > 0.f ? std::clamp(intersection / unionWeight, 0.f, 1.f) : 1.f;
    }

    Recall fuzzyRecall(Sight const& s) const {
        ActiveFeatures queryActive = activeFeatures(s);
        float pressWeight = 0.f, waitWeight = 0.f, bestSimilarity = 0.f;
        float provenPressWeight = 0.f, provenWaitWeight = 0.f;
        float bestProvenSimilarity = 0.f;
        // Search the exact distance band and its neighbours. Each bucket is
        // ranked and capped, so lookup work is bounded independently of total
        // memory size.
        uint32_t previousBucket = std::numeric_limits<uint32_t>::max();
        for (int offset = -1; offset <= 1; ++offset) {
            uint32_t key = memoryBucket(s, offset);
            if (key == previousBucket) continue;
            previousBucket = key;
            for (int action = 0; action < 2; ++action) {
                auto found = bucketIndex[action].find(key);
                if (found == bucketIndex[action].end()) continue;
                auto const& indices = found->second;
                // Bucket vectors are ranked by proof strength, learned
                // difficulty and recency, then capped at 64 entries. Scanning
                // from the front keeps old proven lessons visible even after
                // hundreds of newer observations land in the same bucket.
                size_t take = std::min<size_t>(64, indices.size());
                for (size_t n = 0; n < take; ++n) {
                    size_t index = indices[n];
                    if (index >= lessons[action].size()) continue;
                    auto const& candidate = lessons[action][index];
                    ActiveFeatures fallbackActive;
                    ActiveFeatures const* candidateActive = nullptr;
                    if (index < lessonActive[action].size())
                        candidateActive = &lessonActive[action][index];
                    else {
                        fallbackActive = activeFeatures(candidate);
                        candidateActive = &fallbackActive;
                    }
                    float sim = similaritySparse(s, candidate, queryActive, *candidateActive);
                    if (sim < 0.48f) continue;
                    bestSimilarity = std::max(bestSimilarity, sim);
                    // A route that actually improved the level is stronger
                    // evidence than a state merely observed on a failed run.
                    uint8_t strength = index < lessonStrength[action].size()
                        ? lessonStrength[action][index] : 1;
                    float evidence = static_cast<float>(strength) / 4.f;
                    // A weak failed-run observation can help the neural prior,
                    // but it must never outvote a proven example by itself.
                    float weight = sim * sim * sim * sim * evidence;
                    if (action) pressWeight += weight;
                    else waitWeight += weight;
                    if (strength >= 4) {
                        bestProvenSimilarity = std::max(bestProvenSimilarity, sim);
                        if (action) provenPressWeight += weight;
                        else provenWaitWeight += weight;
                    }
                }
            }
        }
        float total = pressWeight + waitWeight;
        if (total < 0.025f) return {};
        // Weak failed-run examples still participate in the low-strength vote
        // and in neural training, but they cannot dilute or manufacture the
        // confidence of proven transfer. Calibrate confidence only from the
        // proven subset; otherwise 100 weak examples could hide one old, valid
        // lesson even when all 101 examples recommend the same action.
        float provenTotal = provenPressWeight + provenWaitWeight;
        if (provenTotal <= 0.f) return {true, pressWeight / total, 0.f};
        float provenVote = provenPressWeight / provenTotal;
        float provenConsensus = std::abs(provenVote - 0.5f) * 2.f;
        float provenCoverage = std::clamp(provenTotal / 0.35f, 0.f, 1.f);
        float confidence = bestProvenSimilarity * provenConsensus * provenCoverage;
        return {true, provenVote, confidence};
    }

    float think(Sight const& s, int target = -1, float trainingWeight = 1.f) {
        // Sparse input: process active cells only instead of multiplying the
        // entire sensory grid for every hidden neuron.
        std::array<int, INPUTS> active{};
        int activeCount = 0;
        for (int i = 0; i < INPUTS; ++i)
            if (s.v[i]) active[activeCount++] = i;

        float h[HIDDEN], out = w.back();
        for (int j = 0; j < HIDDEN; ++j) {
            float* in = &w[j * (INPUTS + 2)];
            float sum = in[INPUTS];
            for (int k = 0; k < activeCount; ++k) sum += in[active[k]];
            h[j] = std::tanh(sum);
            out += h[j] * in[INPUTS + 1];
        }
        out = std::clamp(out, -40.f, 40.f);
        float p = 1.f / (1.f + std::exp(-out));
        if (target >= 0) {
            // Adam-style updates are substantially less sensitive to the order
            // in which recently seen states arrive. Gradients are clipped and
            // scaled by evidence strength so a failed run cannot overwrite a
            // well-supported decision in a handful of updates.
            if (adamM.size() != w.size()) {
                adamM.assign(w.size(), 0.f);
                adamV.assign(w.size(), 0.f);
                optimizerStep = 0;
                beta1Power = 1.f;
                beta2Power = 1.f;
            }
            ++optimizerStep;
            const float beta1 = 0.9f, beta2 = 0.999f;
            beta1Power *= beta1;
            beta2Power *= beta2;
            const float rate = 0.0045f;
            const float weight = std::clamp(trainingWeight, 0.08f, 1.f);
            const float delta = std::clamp((p - static_cast<float>(target)) * weight, -1.f, 1.f);
            // Recurrence is mathematically equivalent to beta^step but avoids
            // two expensive pow() calls for every sampled lesson.
            const float correction1 = 1.f - beta1Power;
            const float correction2 = 1.f - beta2Power;
            auto update = [&](size_t index, float gradient) {
                gradient = std::clamp(gradient, -2.f, 2.f);
                adamM[index] = beta1 * adamM[index] + (1.f - beta1) * gradient;
                adamV[index] = beta2 * adamV[index] + (1.f - beta2) * gradient * gradient;
                float m = adamM[index] / correction1;
                float v = adamV[index] / correction2;
                w[index] -= rate * m / (std::sqrt(v) + 1.0e-8f);
            };
            update(w.size() - 1, delta);
            for (int j = 0; j < HIDDEN; ++j) {
                size_t base = static_cast<size_t>(j) * (INPUTS + 2);
                float* in = &w[base];
                float outputWeight = in[INPUTS + 1];
                float hiddenDelta = delta * outputWeight * (1.f - h[j] * h[j]);
                update(base + INPUTS + 1, delta * h[j]);
                update(base + INPUTS, hiddenDelta);
                for (int k = 0; k < activeCount; ++k)
                    update(base + static_cast<size_t>(active[k]), hiddenDelta);
            }
            return p;
        }

        lastRecallConfidence = 0.f;
        lastRecallKind = 0;
        auto exact = known.find(s.v);
        if (exact != known.end() && confirmed.contains(s.v)) {
            ++exactRecallHits;
            lastRecallKind = 2;
            lastRecallConfidence = 1.f;
            return exact->second ? 0.995f : 0.005f;
        }

        Recall recall{};
        if (fuzzyRecallEnabled) {
            auto cached = fuzzyRecallCache.find(s.v);
            if (cached != fuzzyRecallCache.end()) {
                recall = cached->second;
                ++fuzzyCacheHits;
            } else {
                recall = fuzzyRecall(s);
                if (fuzzyRecallCache.size() >= MAX_FUZZY_CACHE && !fuzzyRecallCacheOrder.empty()) {
                    fuzzyRecallCache.erase(fuzzyRecallCacheOrder.front());
                    fuzzyRecallCacheOrder.pop_front();
                }
                fuzzyRecallCache.emplace(s.v, recall);
                fuzzyRecallCacheOrder.push_back(s.v);
            }
        }
        if (recall.found && recall.confidence >= 0.30f) {
            ++fuzzyRecallHits;
            lastRecallKind = 1;
            lastRecallConfidence = recall.confidence;
            // High-confidence transferred knowledge can guide a new section,
            // while uncertain neighbours remain a small prior rather than an
            // unconditional command.
            float mix = std::clamp((recall.confidence - 0.42f) * 1.45f, 0.f, 0.72f);
            p = p * (1.f - mix) + recall.pressProbability * mix;
        } else {
            ++recallMisses;
        }
        return p;
    }

    void rebuildActiveCache(int action) {
        lessonActive[action].clear();
        lessonActive[action].reserve(lessons[action].size());
        for (auto const& lesson : lessons[action])
            lessonActive[action].push_back(activeFeatures(lesson));
    }

    static constexpr size_t MAX_RECALLS_PER_BUCKET = 64;

    void pruneBucket(int action, uint32_t key) {
        auto found = bucketIndex[action].find(key);
        if (found == bucketIndex[action].end()) return;
        auto& indices = found->second;
        if (indices.size() <= MAX_RECALLS_PER_BUCKET) return;
        auto rank = [&](size_t index) {
            int strength = index < lessonStrength[action].size()
                ? lessonStrength[action][index] : 1;
            int priority = index < lessonPriority[action].size()
                ? lessonPriority[action][index] : 128;
            // Proven evidence always outranks an unproven observation. Within
            // the same evidence class, difficult and recent examples survive.
            return (strength >= 4 ? 1000000 : 0) + strength * 10000
                + priority * 10 + static_cast<int>(std::min<size_t>(index, 9999));
        };
        std::stable_sort(indices.begin(), indices.end(), [&](size_t a, size_t b) {
            return rank(a) > rank(b);
        });
        indices.resize(MAX_RECALLS_PER_BUCKET);
    }

    void rebuildTrustedIndices(int action) {
        trustedIndices[action].clear();
        trustedIndices[action].reserve(lessonStrength[action].size());
        for (size_t i = 0; i < lessonStrength[action].size(); ++i)
            if (lessonStrength[action][i] >= 4) trustedIndices[action].push_back(i);
    }

    void rebuildBucket(int action) {
        bucketIndex[action].clear();
        for (size_t i = 0; i < lessons[action].size(); ++i)
            bucketIndex[action][memoryBucket(lessons[action][i])].push_back(i);
        std::vector<uint32_t> keys;
        keys.reserve(bucketIndex[action].size());
        for (auto const& entry : bucketIndex[action]) keys.push_back(entry.first);
        for (uint32_t key : keys) pruneBucket(action, key);
        rebuildTrustedIndices(action);
    }

    void remember(Sight const& s, bool press, bool proven = false) {
        auto old = known.find(s.v);
        if (old != known.end()) {
            if (old->second == press) {
                if (proven) {
                    confirmed.insert(s.v);
                    auto const& list = lessons[press ? 1 : 0];
                    auto found = std::find_if(list.begin(), list.end(), [&](Sight const& item) {
                        return item.v == s.v;
                    });
                    if (found != list.end()) {
                        size_t index = static_cast<size_t>(std::distance(list.begin(), found));
                        if (index < lessonStrength[press ? 1 : 0].size())
                            lessonStrength[press ? 1 : 0][index] = 4;
                        rebuildTrustedIndices(press ? 1 : 0);
                    }
                    fuzzyRecallCache.clear();
                    fuzzyRecallCacheOrder.clear();
                }
                return;
            }
            // Only a proven contradictory example can replace a previous
            // decision. An unconfirmed failed run is not allowed to flip a
            // known lesson simply because it happened to see another action.
            if (!proven) return;
            int oldAction = old->second ? 1 : 0;
            auto& oldLessons = lessons[oldAction];
            auto& oldStrength = lessonStrength[oldAction];
            for (size_t i = 0; i < oldLessons.size(); ++i) {
                if (oldLessons[i].v != s.v) continue;
                oldLessons.erase(oldLessons.begin() + static_cast<std::ptrdiff_t>(i));
                if (i < lessonActive[oldAction].size())
                    lessonActive[oldAction].erase(lessonActive[oldAction].begin() + static_cast<std::ptrdiff_t>(i));
                if (i < oldStrength.size()) oldStrength.erase(oldStrength.begin() + static_cast<std::ptrdiff_t>(i));
                if (i < lessonPriority[oldAction].size())
                    lessonPriority[oldAction].erase(lessonPriority[oldAction].begin() + static_cast<std::ptrdiff_t>(i));
                break;
            }
            known.erase(old);
            confirmed.erase(s.v);
            fuzzyRecallCache.clear();
            fuzzyRecallCacheOrder.clear();
            rebuildBucket(oldAction);
            recent[oldAction].clear();
        }

        fuzzyRecallCache.clear();
        fuzzyRecallCacheOrder.clear();
        int action = press ? 1 : 0;
        auto& list = lessons[action];
        auto& strengths = lessonStrength[action];
        uint8_t incomingStrength = proven ? 4 : 1;
        size_t slot = list.size();
        bool bucketWasRebuilt = false;
        if (list.size() >= 5000) {
            uint8_t weakest = 255;
            std::vector<size_t> replaceable;
            for (size_t i = 0; i < strengths.size(); ++i) {
                if (strengths[i] < weakest) {
                    weakest = strengths[i];
                    replaceable.clear();
                    replaceable.push_back(i);
                } else if (strengths[i] == weakest) {
                    replaceable.push_back(i);
                }
            }
            if (replaceable.empty() || incomingStrength < weakest) return;
            if (weakest >= 4) {
                // A proven incoming lesson may replace a fully mastered, low-
                // priority proven lesson. This keeps memory from freezing at
                // 5,000 entries forever, while hard/protected proven examples
                // remain safe and unproven observations still cannot evict them.
                if (!proven) return;
                uint8_t lowestPriority = 255;
                size_t lowestIndex = list.size();
                for (size_t i = 0; i < list.size(); ++i) {
                    uint8_t priority = i < lessonPriority[action].size()
                        ? lessonPriority[action][i] : 128;
                    if (priority < lowestPriority) {
                        lowestPriority = priority;
                        lowestIndex = i;
                    }
                }
                // New lessons start with neutral priority 128. Replace only a
                // proven memory that the learner already predicts reliably.
                if (lowestIndex >= list.size() || lowestPriority >= 128) return;
                slot = lowestIndex;
            } else {
                slot = replaceable[rng() % replaceable.size()];
            }
            known.erase(list[slot].v);
            confirmed.erase(list[slot].v);
            list[slot] = s;
            if (lessonActive[action].size() == list.size())
                lessonActive[action][slot] = activeFeatures(s);
            else rebuildActiveCache(action);
            strengths[slot] = incomingStrength;
            if (slot < lessonPriority[action].size()) lessonPriority[action][slot] = 128;
            rebuildBucket(action);
            bucketWasRebuilt = true;
            recent[action].clear();
        } else {
            list.push_back(s);
            if (lessonActive[action].size() + 1 == list.size())
                lessonActive[action].push_back(activeFeatures(s));
            else rebuildActiveCache(action);
            strengths.push_back(incomingStrength);
            lessonPriority[action].push_back(128);
        }
        known[s.v] = press;
        if (proven) {
            confirmed.insert(s.v);
            if (std::find(trustedIndices[action].begin(), trustedIndices[action].end(), slot)
                == trustedIndices[action].end())
                trustedIndices[action].push_back(slot);
        }
        uint32_t bucket = memoryBucket(s);
        // A full-bank replacement rebuilt the complete bucket index already.
        // Appending again here used to duplicate the replacement slot, giving
        // that single lesson extra voting weight during fuzzy sight-reading.
        if (!bucketWasRebuilt) bucketIndex[action][bucket].push_back(slot);
        pruneBucket(action, bucket);
        recent[action].push_back(slot);
        if (recent[action].size() > 2048)
            recent[action].erase(recent[action].begin(), recent[action].begin() + 1024);
    }

    // Queue training work instead of doing tens of thousands of updates on the
    // death callback. The game loop drains a small slice each frame, keeping
    // input transitions responsive while retaining the same total training
    // budget. The pending count is persisted so a quit does not lose the queue.
    void queueStudy(int times) {
        if (times <= 0) return;
        pendingStudyUpdates = std::clamp(pendingStudyUpdates + times, 0, 200000);
    }

    int studySlice(int budget) {
        int count = std::min(std::max(0, budget), pendingStudyUpdates);
        for (int i = 0; i < count; ++i) {
            int action = i & 1;
            if (trustedIndices[action].empty() && !trustedIndices[1 - action].empty())
                action = 1 - action;
            auto& list = lessons[action];
            auto const& trusted = trustedIndices[action];
            if (list.empty() || trusted.empty()) continue;

            // Pick only lessons that have earned trust. A state seen during one
            // failed attempt is not proof that its action was correct. In older
            // builds those weak examples filled the recent-sample queue and
            // could train the network thousands of times, making one lucky jump
            // look like a reliable rule.
            size_t index = trusted[rng() % trusted.size()];
            int choice = static_cast<int>(rng() % 100);
            if (choice < 30 && !recent[action].empty()) {
                // Prefer recent *trusted* examples, but don't fall back to a
                // weak failed-run example when the recent queue is untrusted.
                bool foundRecent = false;
                for (int tries = 0; tries < 16; ++tries) {
                    size_t candidate = recent[action][rng() % recent[action].size()];
                    if (candidate < list.size() && candidate < lessonStrength[action].size()
                        && lessonStrength[action][candidate] >= 4) {
                        index = candidate;
                        foundRecent = true;
                        break;
                    }
                }
                (void)foundRecent;
            } else if (choice >= 55) {
                // Hard-example sampling among proven lessons only. Weak
                // observations are retained, but cannot dominate training.
                size_t bestCandidate = index;
                uint8_t bestPriority = 0;
                for (int tries = 0; tries < 8; ++tries) {
                    size_t candidate = trusted[rng() % trusted.size()];
                    uint8_t priority = candidate < lessonPriority[action].size()
                        ? lessonPriority[action][candidate] : 128;
                    if (priority >= bestPriority) {
                        bestPriority = priority;
                        bestCandidate = candidate;
                    }
                }
                index = bestCandidate;
            }

            if (index < list.size()) {
                // Trusted examples receive full training weight. Untrusted
                // failed-run observations never reach this point.
                float prediction = think(list[index], action, 1.f);
                float error = std::abs(static_cast<float>(action) - prediction);
                float oldPriority = index < lessonPriority[action].size()
                    ? static_cast<float>(lessonPriority[action][index]) / 255.f : 0.5f;
                float nextPriority = std::clamp(oldPriority * 0.88f
                    + (0.12f * (0.10f + error)), 0.08f, 1.f);
                if (index < lessonPriority[action].size())
                    lessonPriority[action][index] = static_cast<uint8_t>(std::lround(nextPriority * 255.f));
            }
        }
        pendingStudyUpdates -= count;
        return count;
    }

    void study(int times) {
        queueStudy(times);
        while (pendingStudyUpdates > 0) studySlice(4096);
    }

    // Initial bias: test a broad range of distances and spike groupings.
    void teachSpikes() {
        for (int count = 1; count <= 4; ++count) {
            for (int dx = 0; dx < 240; dx += 2) {
                Sight s;
                s.v[CELLS] = 1;
                for (int i = 0; i < count; ++i)
                    s.add(dx + 28.f * i, 0.f, 1);
                remember(s, dx >= 28 - 4 * count && dx <= 112 - 10 * count, true);
            }
        }
        queueStudy(12000);
    }

    void readProofs(std::istream& in) {
        in.clear();
        std::string magic;
        int version = 0;
        size_t count = 0;
        if (!(in >> magic) || magic != "GDAIBRAIN8") return;
        if (!(in >> version >> count) || version != 1 || count > 10000) return;
        for (size_t n = 0; n < count; ++n) {
            Sight state;
            int feature = 0;
            bool terminated = false;
            while (in >> feature) {
                if (feature < 0) { terminated = true; break; }
                if (feature < INPUTS) state.v[feature] = 1;
            }
            if (!terminated) break;
            auto knownState = known.find(state.v);
            if (knownState != known.end()) {
                confirmed.insert(state.v);
                int action = knownState->second ? 1 : 0;
                auto found = std::find_if(lessons[action].begin(), lessons[action].end(),
                    [&](Sight const& item) { return item.v == state.v; });
                if (found != lessons[action].end()) {
                    size_t index = static_cast<size_t>(std::distance(lessons[action].begin(), found));
                    if (index < lessonStrength[action].size()) lessonStrength[action][index] = 4;
                }
            }
        }
        std::string rngMarker;
        if (in >> rngMarker && rngMarker == "RNG") {
            if (!(in >> rng)) rng.seed(1);
        }
        std::string metadataMagic;
        int metadataVersion = 0;
        int pending = 0;
        if (in >> metadataMagic && metadataMagic == "GDAIBRAIN9"
            && in >> metadataVersion >> pending && metadataVersion == 1) {
            pendingStudyUpdates = std::clamp(pending, 0, 200000);
            for (int action = 0; action < 2; ++action) {
                size_t count = 0;
                if (!(in >> count) || count > 5000) {
                    pendingStudyUpdates = 0;
                    break;
                }
                for (size_t i = 0; i < count; ++i) {
                    int value = 1;
                    if (!(in >> value)) { pendingStudyUpdates = 0; break; }
                    if (i < lessonStrength[action].size())
                        lessonStrength[action][i] = static_cast<uint8_t>(std::clamp(value, 1, 4));
                }
            }
        }
        std::string priorityMagic;
        int priorityVersion = 0;
        if (in >> priorityMagic && priorityMagic == "GDAIBRAIN10"
            && in >> priorityVersion && priorityVersion == 1) {
            for (int action = 0; action < 2; ++action) {
                size_t count = 0;
                if (!(in >> count) || count > 5000) break;
                for (size_t i = 0; i < count; ++i) {
                    int value = 128;
                    if (!(in >> value)) break;
                    if (i < lessonPriority[action].size())
                        lessonPriority[action][i] = static_cast<uint8_t>(std::clamp(value, 1, 255));
                }
            }
        }
        std::string optimizerMagic;
        int optimizerVersion = 0;
        uint64_t savedStep = 0;
        float savedBeta1Power = 1.f, savedBeta2Power = 1.f;
        size_t optimizerCount = 0;
        if (in >> optimizerMagic && optimizerMagic == "GDAIBRAIN11"
            && in >> optimizerVersion >> savedStep >> savedBeta1Power
                >> savedBeta2Power >> optimizerCount && optimizerVersion == 1) {
            if (optimizerCount == w.size() && std::isfinite(savedBeta1Power)
                && std::isfinite(savedBeta2Power) && savedBeta1Power > 0.f
                && savedBeta1Power <= 1.f && savedBeta2Power > 0.f
                && savedBeta2Power <= 1.f) {
                std::vector<float> loadedM(optimizerCount), loadedV(optimizerCount);
                bool valid = true;
                for (size_t i = 0; i < optimizerCount; ++i) {
                    if (!(in >> loadedM[i] >> loadedV[i])
                        || !std::isfinite(loadedM[i]) || !std::isfinite(loadedV[i])
                        || std::abs(loadedM[i]) > 1000.f || loadedV[i] < 0.f
                        || loadedV[i] > 1000.f) {
                        valid = false;
                        break;
                    }
                }
                if (valid) {
                    adamM = std::move(loadedM);
                    adamV = std::move(loadedV);
                    optimizerStep = savedStep;
                    beta1Power = savedBeta1Power;
                    beta2Power = savedBeta2Power;
                }
            }
        }
        // A proof marker is authoritative even if an older strength metadata
        // extension was incomplete or truncated.
        for (auto const& key : confirmed) {
            auto found = known.find(key);
            if (found == known.end()) continue;
            int action = found->second ? 1 : 0;
            auto lesson = std::find_if(lessons[action].begin(), lessons[action].end(),
                [&](Sight const& item) { return item.v == key; });
            if (lesson != lessons[action].end()) {
                size_t index = static_cast<size_t>(std::distance(lessons[action].begin(), lesson));
                if (index < lessonStrength[action].size()) lessonStrength[action][index] = 4;
            }
        }
        rebuildTrustedIndices(0);
        rebuildTrustedIndices(1);
    }

    // Older v7 saves may contain neural weights trained heavily on single-run
    // guesses. Keep the saved observations, but remove their old trust labels
    // and rebuild the network from safe starter lessons and future proven runs.
    void resetForSafeRelearn() {
        confirmed.clear();
        for (int action = 0; action < 2; ++action) {
            std::fill(lessonStrength[action].begin(), lessonStrength[action].end(), 1);
            std::fill(lessonPriority[action].begin(), lessonPriority[action].end(), 128);
            recent[action].clear();
            rebuildBucket(action);
        }
        for (auto& value : w)
            value = std::uniform_real_distribution<float>(-0.1f, 0.1f)(rng);
        adamM.clear();
        adamV.clear();
        optimizerStep = 0;
        beta1Power = beta2Power = 1.f;
        pendingStudyUpdates = 0;
        fuzzyRecallCache.clear();
        fuzzyRecallCacheOrder.clear();
        teachSpikes();
    }

    void readLegacy(std::istream& in) {
        Brain fresh;
        *this = std::move(fresh);
        constexpr size_t OLD_WEIGHT_COUNT = (LEGACY_INPUTS + 2) * HIDDEN + 1;
        std::vector<float> oldWeights(OLD_WEIGHT_COUNT);
        for (auto& value : oldWeights) {
            if (!(in >> value) || !std::isfinite(value) || std::abs(value) > 1000.f) {
                *this = Brain();
                teachSpikes();
                return;
            }
        }
        for (int j = 0; j < HIDDEN; ++j) {
            float* dst = &w[j * (INPUTS + 2)];
            float const* src = &oldWeights[j * (LEGACY_INPUTS + 2)];
            std::copy(src, src + LEGACY_INPUTS + 2, dst);
        }
        w.back() = oldWeights.back();

        int press = 0, index = 0;
        while (in >> press) {
            Sight lesson;
            bool terminated = false;
            while (in >> index) {
                if (index < 0) { terminated = true; break; }
                if (index < LEGACY_INPUTS) lesson.v[index] = 1;
            }
            if (!terminated) break;
            remember(lesson, (press & 1) != 0, press >= 2);
        }
        readProofs(in);
    }

    void write(std::ostream& out) const {
        // Preserve enough digits for a true float round-trip. The default
        // ostream precision (six significant digits) slowly perturbed weights
        // on every restart and made long-running learning less stable.
        out << std::setprecision(std::numeric_limits<float>::max_digits10);
        for (float x : w) out << x << ' ';
        for (int press = 0; press < 2; ++press) {
            for (auto const& s : lessons[press]) {
                out << '\n' << press;
                for (int i = 0; i < INPUTS; ++i)
                    if (s.v[i]) out << ' ' << i;
                out << " -1";
            }
        }
        out << "\nGDAIBRAIN8 1 " << confirmed.size() << '\n';
        for (auto const& key : confirmed) {
            for (int i = 0; i < INPUTS; ++i)
                if (key[i]) out << i << ' ';
            out << "-1\n";
        }
        out << "RNG\n" << rng << '\n';
        out << "GDAIBRAIN9 1 " << pendingStudyUpdates << ' ';
        for (int action = 0; action < 2; ++action) {
            out << lessonStrength[action].size();
            for (uint8_t strength : lessonStrength[action]) out << ' ' << static_cast<int>(strength);
            out << ' ';
        }
        out << "\nGDAIBRAIN10 1 ";
        for (int action = 0; action < 2; ++action) {
            out << lessonPriority[action].size();
            for (uint8_t priority : lessonPriority[action]) out << ' ' << static_cast<int>(priority);
            out << ' ';
        }
        out << "\nGDAIBRAIN11 1 " << optimizerStep << ' ' << beta1Power << ' '
            << beta2Power << ' ';
        size_t optimizerCount = adamM.size() == w.size() && adamV.size() == w.size()
            ? w.size() : 0;
        out << optimizerCount;
        for (size_t i = 0; i < optimizerCount; ++i)
            out << ' ' << adamM[i] << ' ' << adamV[i];
        out << '\n';
    }

    void read(std::istream& in) {
        fuzzyRecallCache.clear();
        fuzzyRecallCacheOrder.clear();
        fuzzyCacheHits = 0;
        adamM.clear();
        adamV.clear();
        optimizerStep = 0;
        beta1Power = beta2Power = 1.f;
        for (auto& x : w) {
            if (!(in >> x) || !std::isfinite(x) || std::abs(x) > 1000.f) {
                *this = Brain();
                teachSpikes();
                return;
            }
        }
        int press, i;
        size_t loadedLessons = 0;
        while (loadedLessons < 10000 && in >> press) {
            Sight s;
            bool terminated = false;
            while (in >> i) {
                if (i < 0) { terminated = true; break; }
                if (i < INPUTS) s.v[i] = 1;
            }
            if (!terminated) break; // ignore a truncated final lesson
            remember(s, (press & 1) != 0, press >= 2);
            ++loadedLessons;
        }
        readProofs(in);
    }
};

// Per-level mutation portfolio. Instead of rotating through every edit type
// forever, the learner measures which families improve progress for each
// movement mode and uses an upper-confidence-bound policy to allocate future
// attempts. Every family still gets an initial trial, so an early unlucky
// result cannot permanently disable an operator.
struct MutationBandit {
    static constexpr int ARMS = 6;
    using Counts = std::array<std::array<uint32_t, ARMS>, MODE_COUNT>;
    using Rewards = std::array<std::array<double, ARMS>, MODE_COUNT>;
    Counts trials{};
    Rewards rewardSums{};

    int choose(int mode, std::mt19937& rng, int availableArms = ARMS) const {
        availableArms = std::clamp(availableArms, 1, ARMS);
        uint8_t mask = static_cast<uint8_t>((1u << availableArms) - 1u);
        return chooseMasked(mode, rng, mask);
    }

    int chooseMasked(int mode, std::mt19937& rng, uint8_t allowedMask) const {
        mode = std::clamp(mode, 0, MODE_COUNT - 1);
        allowedMask &= static_cast<uint8_t>((1u << ARMS) - 1u);
        if (allowedMask == 0) return -1;
        uint64_t total = 0;
        for (int arm = 0; arm < ARMS; ++arm)
            if (allowedMask & (1u << arm)) total += trials[mode][arm];
        for (int arm = 0; arm < ARMS; ++arm)
            if ((allowedMask & (1u << arm)) && trials[mode][arm] == 0) return arm;

        double bestScore = -std::numeric_limits<double>::infinity();
        int bestArm = -1;
        for (int arm = 0; arm < ARMS; ++arm) {
            if ((allowedMask & (1u << arm)) == 0) continue;
            double count = static_cast<double>(trials[mode][arm]);
            double mean = rewardSums[mode][arm] / count;
            double explore = std::sqrt(2.0 * std::log(static_cast<double>(total) + 1.0) / count);
            double score = mean + explore;
            if (score > bestScore) { bestScore = score; bestArm = arm; }
            else if (std::abs(score - bestScore) < 1.0e-12 && (rng() & 1u)) bestArm = arm;
        }
        return bestArm;
    }

    void observe(int mode, int arm, double reward) {
        mode = std::clamp(mode, 0, MODE_COUNT - 1);
        if (arm < 0 || arm >= ARMS || !std::isfinite(reward)) return;
        reward = std::clamp(reward, 0.0, 1.0);
        auto& count = trials[mode][arm];
        auto& sum = rewardSums[mode][arm];
        // Keep the statistic numerically bounded during very long sessions.
        if (count >= 1000000u) {
            count /= 2u;
            sum *= 0.5;
        }
        ++count;
        sum += reward;
    }

    double averageReward(int mode, int arm) const {
        mode = std::clamp(mode, 0, MODE_COUNT - 1);
        if (arm < 0 || arm >= ARMS || trials[mode][arm] == 0) return 0.0;
        return rewardSums[mode][arm] / static_cast<double>(trials[mode][arm]);
    }
};

struct Press { int start, length; int mode = -1; }; // mode -1 is legacy/unbound

// A compact, testable description of the player's state during an accepted
// route. The trace is diagnostic evidence: it never changes the controls.
struct TraceSample {
    int step = 0;
    float x = 0.f, y = 0.f, vy = 0.f;
    int mode = Cube;
    bool grounded = false, inputDown = false;
};

struct TraceComparison {
    bool comparable = false;
    bool drift = false;
    bool earlyEnd = false;
    int compared = 0;
    int firstDrift = -1;
    float maxPositionDelta = 0.f;
};

inline TraceComparison compareTraces(std::vector<TraceSample> const& expected,
                                     std::vector<TraceSample> const& actual) {
    TraceComparison result;
    if (expected.empty() || actual.empty()) return result;

    size_t e = 0, a = 0;
    while (e < expected.size() && a < actual.size()) {
        auto const& x = expected[e];
        auto const& y = actual[a];
        if (x.step < y.step) { ++e; continue; }
        if (y.step < x.step) { ++a; continue; }
        ++result.compared;
        float dx = std::abs(x.x - y.x);
        float dy = std::abs(x.y - y.y);
        float dv = std::abs(x.vy - y.vy);
        result.maxPositionDelta = std::max(result.maxPositionDelta, std::max(dx, dy));
        if (!result.drift && (x.mode != y.mode || x.grounded != y.grounded
            || x.inputDown != y.inputDown || dx > 3.5f || dy > 5.5f || dv > 5.f)) {
            result.drift = true;
            result.firstDrift = x.step;
        }
        ++e;
        ++a;
    }

    result.comparable = result.compared >= 2;
    // A replay which terminates well before the accepted trace is itself a
    // divergence, even when it dies before enough samples exist for a normal
    // position comparison (the old implementation reported only "too few").
    int expectedEnd = expected.back().step;
    int actualEnd = actual.back().step;
    if (expectedEnd - actualEnd >= 4) {
        result.earlyEnd = true;
        result.drift = true;
        if (result.firstDrift < 0) result.firstDrift = actualEnd + 4;
    }
    return result;
}

class Search {
public:
    std::vector<Press> best;
    int bestStep = 0;
    int stuck = 0;
    bool beaten = false;
    char const* doing = "starting";
    char const* technique = "none yet";
    float wait = 0.5f, jump = 0.5f;
    MutationBandit mutationBandit;

    void clear() { *this = Search(); }

    void setAnchor(int step) { anchorStep = std::max(0, step); }
    void setTimingRefinementEnabled(bool enabled) {
        timingRefinementEnabled = enabled;
        if (!enabled) refinementActive = false;
    }
    void clearOldTimingRefinement() {
        refinementActive = false;
        refinementPending = false;
        refinementPendingCursor = -1;
        refinementCursor = 0;
    }
    int getAnchor() const { return anchorStep; }
    int targetStep() const { return frontierTargetStep; }
    int targetKind() const { return frontierTargetKind; }
    int targetInTicks(int currentStep) const {
        return frontierTargetStep < 0 ? -1 : frontierTargetStep - currentStep;
    }
    float estimatedHorizontalSpeed() const { return estimatedSpeedPerTick; }
    float horizontalSpeedUncertainty() const { return estimatedSpeedVariance; }
    int baselineDriftStreak() const { return baselineDriftStreakCount; }
    int experimentCount() const { return experiments; }
    int duplicateCount() const { return duplicateCandidates; }
    int releaseGapCount() const { return static_cast<int>(released.size()); }
    int lastCandidateStart() const { return candidateStart; }
    int lastCandidateLength() const { return candidateLength; }
    int lastCandidateMode() const { return candidateMode; }
    int refinementRemaining() const { return refinementActive ? std::max(0, 22 - refinementCursor) : 0; }
    bool isRefiningTiming() const { return refinementActive; }
    int motionStallEvents() const { return stallEvents; }
    int currentControlMode() const { return frontierMode; }
    int modeSwitchEvents() const { return modeSwitchEventsCount; }
    bool isBaselineReplay() const { return baselineReplayAttempt; }

    // Stable signature for the accepted path. It intentionally excludes the
    // temporary candidate's forced/release windows so callers can compare a
    // replay against the path that was actually accepted and saved.
    uint64_t bestFingerprint() const {
        uint64_t hash = 0xCBF29CE484222325ULL;
        auto mix = [&](uint64_t value) {
            hash = (hash ^ value) * 0x100000001B3ULL;
        };
        mix(static_cast<uint64_t>(bestStep));
        mix(static_cast<uint64_t>(best.size()));
        for (auto const& p : best) {
            mix(static_cast<uint64_t>(std::max(0, p.start)));
            mix(static_cast<uint64_t>(std::max(0, p.length)));
            mix(static_cast<uint64_t>(p.mode + 2));
        }
        return hash;
    }

    void setRandomSeed(uint32_t seed) { rng.seed(seed); }

    void begin(bool watch) {
        if (!original.empty()) best = original;
        run.clear();
        seen.clear();
        original.clear();
        watching = watch;
        candidateActive = false;
        candidateOperator = -1;
        candidateOperatorMode = frontierMode;
        refinementPending = false;
        refinementPendingCursor = -1;
        baselineReplayAttempt = !watch && !beaten && stuck == 0
            && (!best.empty() || bestStep > 0);
        bestCursor = 0;
        replayUntilStep = bestStep;
        held = choice = false;
        forced.clear();
        released.clear();
        cut = std::numeric_limits<int>::max();
        attemptTargetStep = -1;
        attemptTargetKind = -1;
        attemptTargetMode = -1;
        previousSampleStep = -1;
        previousSampleX = 0.f;
        resetSpeedEstimate();
        brainHoldTicks = 0;
        brainReleaseTicks = 0;
        lastBrainWasFlying = false;
        lastBrainMode = Cube;
        haveGroundSample = false;
        previousGrounded = false;
        jumpWasObserved = false;
        observedJumpStart = -1;
        lastControlMode = -1;
        modeSwitchReleaseUntil = -1;
        motionProbeStep = -1;
        motionProbeX = 0.f;
        stagnantWindows = 0;
        stallPulseStart = -1;
        stallPulseUntil = -1;
        stallPulseOffset = 0;
        technique = "following the best path";
        if (watch) {
            clearRetryCandidate();
            refreshReplayCache();
            return;
        }

        // A failed candidate is never blindly replayed. Each new learning
        // attempt produces a different normalized button schedule.
        clearRetryCandidate();

        if (beaten && !best.empty()) {
            original = best;
            int i = pick(0, static_cast<int>(best.size()) - 1);
            int oldStart = best[i].start;
            int oldLength = best[i].length;
            int oldMode = best[i].mode;
            bool removeInput = pick(0, 1) != 0;
            if (removeInput) {
                best.erase(best.begin() + i);
                cut = std::max(anchorStep, oldStart - 2);
                technique = "removing an unnecessary input";
            } else {
                best[i].start = std::max(anchorStep, best[i].start + pick(-8, 8));
                best[i].length = std::clamp(best[i].length + pick(-8, 24), 1, 240);
                cut = std::max(anchorStep, std::min(oldStart, best[i].start) - 2);
                technique = "optimising the winning path";
            }
            std::stable_sort(best.begin(), best.end(), [](Press const& a, Press const& b) {
                return a.start < b.start;
            });
            candidateStart = oldStart;
            candidateLength = oldLength;
            candidateMode = removeInput ? 3 : 9;
            candidateControlMode = oldMode >= 0 ? oldMode : frontierMode;
            candidateActive = true;
            snapshotCandidate();
            refreshReplayCache();
            return;
        }

        if (stuck == 0) {
            cut = std::max(anchorStep, bestStep - 240);
            technique = "reading the next section";
            refreshReplayCache();
            return;
        }

        proposeCandidate();
        refreshReplayCache();
    }

    template <class Sense>
    bool down(int step, Brain& brain, Sense sense,
              bool objectAwareTargets = true, bool adaptiveHolds = true,
              bool antiStall = true, int currentMode = -1) {
        bool press = false;
        int effectiveMode = currentMode < 0 ? Cube : std::clamp(currentMode, 0, MODE_COUNT - 1);
        if (currentMode >= 0) {
            if (lastControlMode >= 0 && effectiveMode != lastControlMode) {
                modeSwitchReleaseUntil = step + 3;
                brainHoldTicks = 0;
                brainReleaseTicks = 0;
                choice = false;
                ++modeSwitchEventsCount;
                frontierTargetStep = -1;
                frontierTargetKind = -1;
                frontierTargetMode = -1;
                attemptTargetStep = -1;
                attemptTargetKind = -1;
                attemptTargetMode = -1;
                previousSampleStep = -1;
                resetSpeedEstimate();
            }
            lastControlMode = effectiveMode;
            frontierMode = effectiveMode;
        }
        // best is the complete, known input schedule up to bestStep. Earlier
        // versions stopped replaying that schedule at `cut` and asked the neural
        // net to decide again, so edited timings were saved but never executed.
        // Replaying the candidate schedule makes every timing/hold/removal edit
        // real. Neural exploration is reserved for the section beyond the frontier.
        // A saved route includes its neutral (released) intervals too. Do not
        // switch back to neural decisions just because the next saved press is
        // tagged for a different mode. That old gate could inject an unplanned
        // jump before a later ship/wave action and make a supposedly identical
        // replay behave differently on the first spike.
        bool hasRecordedPath = bestStep > 0 || !best.empty();
        bool knownPath = watching || beaten
            || (step <= replayUntilStep && hasRecordedPath)
            // An edited candidate can intentionally contain no presses (for
            // example, testing removal of the only same-height jump). It must
            // still replay as an empty schedule instead of falling back to the
            // neural policy and silently reintroducing the removed input.
            || !original.empty() || !forced.empty() || !released.empty();
        if (knownPath) {
            doing = beaten ? "replaying the winning path" : "replaying the saved path";
            // The path is sorted at creation/load time. Advance a cursor instead
            // of scanning every saved interval on every physics tick. This keeps
            // long-level replay cost close to O(1) per tick.
            while (bestCursor < best.size()
                && best[bestCursor].start + best[bestCursor].length <= step)
                ++bestCursor;
            for (size_t i = bestCursor; i < best.size() && best[i].start <= step; ++i) {
                auto& p = best[i];
                if (step < p.start + p.length) {
                    // Bind old 6.6 schedules to the mode in which each interval
                    // first executes. A cube hold can no longer leak through a
                    // portal and become a permanent ship thrust input.
                    if (p.mode < 0) p.mode = effectiveMode;
                    if (p.mode == effectiveMode) press = true;
                }
            }
            if (forcing(step, effectiveMode)) {
                press = true;
                doing = "testing a new input";
            }
            if (step % 4 == 0) {
                Sight key = sense();
                updateTargetEstimate(step, key, objectAwareTargets);
                observeJumpLanding(step, key, effectiveMode);
                seen.push_back({step, key, press});
            }
        } else {
            int decisionInterval = decisionCadence(effectiveMode, targetInTicks(step));
            if (step % decisionInterval == 0 && brainReleaseTicks == 0) {
                Sight key = sense();
                updateTargetEstimate(step, key, objectAwareTargets);
                jump = brain.think(key);
                wait = 1.f - jump;
                choice = jump > 0.5f;
                lastBrainWasFlying = key.flying();
                lastBrainMode = effectiveMode;
                doing = choice ? "memory says press" : "memory says wait";

                // Ship and wave are continuous vertical controls: pressing adds
                // upward force and releasing allows the player to descend. Use
                // nearby obstacle lanes plus measured vertical velocity, rather
                // than treating these modes like a cube's tap-to-jump mechanic.
                int visualHint = (effectiveMode == Ship || effectiveMode == Wave)
                    ? key.flightHint() : 0;
                bool visuallyGuided = visualHint != 0;
                if (visuallyGuided) {
                    choice = visualHint > 0;
                    doing = effectiveMode == Ship ? "visual ship steering" : "visual wave steering";
                }

                // Exploration remains active, but never randomly reverses a
                // non-neutral visual steering decision in the same control tick.
                float uncertainty = 1.f - std::abs(jump - 0.5f) * 2.f;
                float exploreRate = std::clamp(
                    0.08f + uncertainty * 0.52f + std::min(stuck, 40) * 0.004f,
                    0.08f, 0.72f);
                if (effectiveMode == Ship || effectiveMode == Wave)
                    exploreRate = std::min(exploreRate, 0.08f + std::min(stuck, 30) * 0.006f);
                // Do not randomly overwrite a high-confidence memory read. New
                // and uncertain states still explore aggressively; exact or
                // strongly transferred knowledge is replayed consistently.
                if (brain.recallKind() == 2)
                    exploreRate = std::min(exploreRate, 0.015f);
                else if (brain.recallKind() == 1 && brain.recallConfidence() >= 0.70f)
                    exploreRate = std::min(exploreRate, 0.055f);
                if (!visuallyGuided && pick(0, 999) < static_cast<int>(exploreRate * 1000.f)) {
                    choice = pick(0, 1) != 0;
                    doing = "exploring a different input";
                }
                seen.push_back({step, key, choice});
            }

            if (brainReleaseTicks > 0) {
                press = false;
                --brainReleaseTicks;
                choice = false;
                brainHoldTicks = 0;
                doing = "releasing after a long hold";
            } else {
                press = choice;
                if (press) {
                    ++brainHoldTicks;
                    // Avoid the endless held-jump failure mode in unexplored
                    // sections. Flying modes need longer control windows than
                    // cube/robot-style modes; known, learned holds are untouched.
                    int baseHold = 48, capHold = 240, baseRelease = 4;
                    switch (lastBrainMode) {
                        case Ship:   baseHold = 72; capHold = 180; baseRelease = 18; break;
                        case Wave:   baseHold = 18; capHold = 48;  baseRelease = 12; break;
                        case Swing:  baseHold = 48; capHold = 120; baseRelease = 18; break;
                        case Ufo:    baseHold = 3;  capHold = 8;   baseRelease = 8; break;
                        case Ball:   baseHold = 2;  capHold = 4;   baseRelease = 10; break;
                        case Spider: baseHold = 2;  capHold = 6;   baseRelease = 8; break;
                        case Robot:  baseHold = 48; capHold = 180; baseRelease = 6; break;
                        default: break;
                    }
                    int maxHold = baseHold;
                    if (adaptiveHolds) {
                        int growth = std::min(stuck, 40) * (lastBrainMode == Ship ? 3 : 4);
                        maxHold = std::min(capHold, baseHold + growth);
                    }
                    if (brainHoldTicks >= maxHold) {
                        press = false;
                        choice = false;
                        brainHoldTicks = 0;
                        brainReleaseTicks = adaptiveHolds
                            ? baseRelease + std::min(stuck / 5, 12) : baseRelease;
                        doing = "releasing for mode control";
                    }
                } else {
                    brainHoldTicks = 0;
                }
            }

            if (forcing(step, effectiveMode)) {
                press = true;
                doing = "testing a new input";
            }
        }

        // Release windows have final priority over ordinary and forced presses.
        // This is what lets an experiment split a long, otherwise endless hold.
        if (releasing(step, effectiveMode)) {
            press = false;
            doing = "testing a release gap";
        }

        // Detect a run that advances only a tiny amount for a sustained period.
        // In that case, temporarily replace the stale control with a pulse train
        // whose phase changes for each experiment. This is a last-resort escape
        // hatch, not the normal control path.
        if (!watching && antiStall && step % 24 == 0) {
            Sight motion = sense();
            if (motionProbeStep >= 0 && step > motionProbeStep) {
                float moved = std::abs(motion.worldX - motionProbeX);
                if (moved < 1.25f) ++stagnantWindows;
                else stagnantWindows = 0;
                if (stagnantWindows >= 4) {
                    stallPulseStart = step;
                    stallPulseUntil = step + 144;
                    stallPulseOffset = (experiments * 7 + stallEvents * 11) % 31;
                    ++stallEvents;
                    stagnantWindows = 0;
                }
            }
            motionProbeStep = step;
            motionProbeX = motion.worldX;
        }
        if (stallPulseStart >= 0 && step <= stallPulseUntil) {
            int phase = (step - stallPulseStart + stallPulseOffset) % 32;
            press = (phase < 4) || (phase >= 13 && phase < 17);
            doing = "breaking a movement stall";
        }

        // Always release briefly after a mode portal so an input learned for the
        // previous mode cannot carry through the transition (notably cube -> ship).
        if (step <= modeSwitchReleaseUntil) {
            press = false;
            doing = "settling after mode portal";
        }

        if (press && !held) run.push_back({step, 1, effectiveMode});
        else if (press && !run.empty() && run.back().mode == effectiveMode)
            run.back().length = step - run.back().start + 1;
        else if (press) run.push_back({step, 1, effectiveMode});
        held = press;
        return press;
    }

    bool end(int step, bool completed, Brain& brain,
             float progressPercent = -1.f, float previousBestPercent = -1.f,
             int studyBudget = -1, bool trustworthyAttempt = true) {
        if (watching) return false;
        if (!trustworthyAttempt) {
            // A baseline replay that disagreed with its own accepted trace is
            // not a valid learning sample. Do not update the best path, memory
            // bank, or training queue from a desynchronised run. Require two
            // consecutive baseline divergences before unfreezing search; a
            // single random hiccup must not rewrite a route, but persistent
            // drift must eventually trigger a fresh, controlled experiment.
            if (baselineReplayAttempt) {
                baselineDriftStreakCount = std::min(3, baselineDriftStreakCount + 1);
                if (baselineDriftStreakCount >= 2)
                    stuck = std::min(100000, stuck + 1);
            }
            if (!original.empty()) { best = original; original.clear(); }
            candidateActive = false;
            refinementPending = false;
            refinementPendingCursor = -1;
            run.clear();
            seen.clear();
            forced.clear();
            released.clear();
            refreshReplayCache();
            doing = "quarantined: replay drift";
            technique = "waiting for a stable baseline replay";
            return false;
        }
        if (trustworthyAttempt && baselineReplayAttempt)
            baselineDriftStreakCount = 0;
        if (refinementPending) {
            refinementCursor = std::max(refinementCursor, refinementPendingCursor + 1);
            refinementPending = false;
        }
        // Step count alone is not progress: a player can move only a pixel or
        // remain near one obstacle while the timer keeps advancing. When the
        // caller supplies percent, require a meaningful percentage gain before
        // resetting the stuck counter. Legacy/unit-test callers keep step logic.
        int previousBestStep = bestStep;
        // Tiny percentage creep is not enough to call a jump successful. A
        // candidate must gain a visible amount of level progress AND survive
        // at least another 0.15 seconds beyond the old frontier. The very first
        // route keeps a smaller threshold so the AI can establish its starting
        // path even on short levels.
        float requiredPercentGain = previousBestStep <= 0 ? 0.05f : 0.15f;
        int requiredStepGain = previousBestStep <= 0 ? 24 : 36;
        bool meaningfulProgress = progressPercent >= 0.f && previousBestPercent >= 0.f
            ? (progressPercent >= previousBestPercent + requiredPercentGain
                && step >= previousBestStep + requiredStepGain)
            : step > previousBestStep;
        bool better = completed
            ? (!beaten || run.size() < (original.empty() ? best : original).size())
            : (!beaten && meaningfulProgress);

        // Reward only trusted experiments. A candidate that improves progress
        // is a success; a quarantined replay never updates the operator model.
        if (candidateActive && candidateOperator >= 0 && trustworthyAttempt) {
            mutationBandit.observe(candidateOperatorMode, candidateOperator,
                better ? 1.0 : 0.0);
        }
        candidateOperator = -1;

        // Failed-run observations are kept as tentative notes, not trusted
        // instructions. A random jump that happens not to kill the player once
        // must not become a permanent rule. Only a completed run, the tested
        // action window that produced a real improvement, and the newly passed
        // section beyond an already-known frontier can earn trust.
        int candidateWindowStart = candidateStart - 12;
        int candidateWindowEnd = candidateStart + std::max(candidateLength, 1) + 60;
        for (auto const& s : seen) {
            if (!completed && s.step >= step - 24) continue;
            bool provenState = completed;
            if (!provenState && better && previousBestStep > 0) {
                bool testedActionWindow = candidateActive
                    && s.step >= candidateWindowStart && s.step <= candidateWindowEnd;
                bool newlyPassedSection = s.step > previousBestStep && s.step < step - 24;
                provenState = testedActionWindow || newlyPassedSection;
            }
            brain.remember(s.key, s.press, provenState);
        }
        // Spend more learning time on a section that has resisted repeated
        // attempts, with a firm cap to keep death/attempt transitions responsive.
        brain.queueStudy(studyBudget >= 0 ? studyBudget
            : std::clamp(8000 + std::min(stuck, 50) * 320, 8000, 24000));

        if (!original.empty()) {
            best = original;
            original.clear();
        }

        if (better) {
            best = mergeSegment(run);
            bestStep = std::max(bestStep, step);
            sameHeightActions.clear(); // observations belonged to the old frontier
            stuck = 0;
            tried.clear();
            clearRetryCandidate();
            // A candidate that genuinely advanced the route becomes the pivot
            // for a local, multi-resolution timing sweep. The optimizer first
            // tests +/-12, 6, 3 and 1 physics ticks, then hold-duration changes.
            // Removing an input is validated separately and is not refined.
            if (timingRefinementEnabled && candidateActive
                && candidateMode != 3 && candidateMode != 5 && candidateLength > 0) {
                refinementActive = true;
                refinementCenter = candidateStart;
                refinementCursor = 0;
                refinementMode = std::clamp(candidateControlMode, 0, MODE_COUNT - 1);
            }
        } else {
            ++stuck;
            // No identical-candidate retry is scheduled. Legacy retry fields
            // remain readable for compatibility with older save-file formats.
            clearRetryCandidate();
        }
        if (completed) beaten = true;
        candidateActive = false;
        refreshReplayCache();
        return better;
    }

    void write(std::ostream& out) const {
        // If a candidate is still being tested (e.g. the player pauses and
        // quits), persist the last accepted path, not its unverified mutation.
        auto const& savedBest = original.empty() ? best : original;
        out << bestStep << ' ' << beaten << ' ' << savedBest.size() << '\n';
        for (auto const& p : savedBest) out << p.start << ' ' << p.length << '\n';
        out << tried.size() << '\n';
        for (auto id : tried) out << id << '\n';
        out << stuck << '\n';
        // Keep the historical two-integer tail readable, but reinterpret its
        // second value as the current object target tick. GDAI65 and GDAI66 are
        // append-only extensions, so older save files remain valid.
        out << anchorStep << ' ' << frontierTargetStep << '\n';
        out << "GDAI65 1 " << experiments << ' ' << duplicateCandidates << ' '
            << frontierTargetKind << ' ' << retryReady << ' ' << retriesLeft << ' '
            << retryCut << ' ' << retryStart << ' ' << cut << '\n';
        auto writePresses = [&](std::vector<Press> const& list) {
            out << list.size() << '\n';
            for (auto const& p : list) out << p.start << ' ' << p.length << '\n';
        };
        writePresses(retryBest);
        writePresses(retryOriginal);
        writePresses(retryForced);
        out << "RNG\n" << rng << '\n';
        out << "GDAI66 1 " << candidateStart << ' ' << candidateLength << ' '
            << candidateMode << ' ' << stallEvents << '\n';
        writePresses(released);
        out << "GDAI67 1 " << savedBest.size();
        for (auto const& p : savedBest) out << ' ' << p.mode;
        out << ' ' << frontierMode << ' ' << modeSwitchEventsCount << ' '
            << frontierTargetMode << '\n';
        out << "GDAI68 1 " << refinementActive << ' ' << refinementCenter << ' '
            << refinementCursor << ' ' << refinementMode << '\n';
        out << "GDAI69 1 " << baselineDriftStreakCount << '\n';
        out << "GDAI70 1";
        for (int mode = 0; mode < MODE_COUNT; ++mode)
            for (int arm = 0; arm < MutationBandit::ARMS; ++arm)
                out << ' ' << mutationBandit.trials[mode][arm]
                    << ' ' << std::setprecision(17) << mutationBandit.rewardSums[mode][arm];
        out << '\n';
    }

    bool read(std::istream& in) {
        clear();
        size_t n = 0;
        if (!(in >> bestStep >> beaten >> n) || bestStep < 0 || bestStep > 100000000 || n > 100000) {
            clear();
            return false;
        }
        best.resize(n);
        for (auto& p : best) {
            if (!(in >> p.start >> p.length) || p.start < 0 || p.start > 100000000
                || p.length < 1 || p.length > 100000 || p.start > 100000000 - p.length) {
                clear();
                return false;
            }
        }
        uint64_t id;
        if (in >> n) {
            if (n > 1000000) { clear(); return false; }
            while (n-- > 0 && in >> id) tried.insert(id);
        }
        if (!(in >> stuck)) stuck = 0;
        if (!(in >> anchorStep >> frontierTargetStep)) {
            anchorStep = 0;
            frontierTargetStep = -1;
            in.clear();
        }
        anchorStep = std::max(0, anchorStep);
        stuck = std::clamp(stuck, 0, 100000);

        std::string magic;
        int extensionVersion = 0;
        if (in >> magic && magic == "GDAI65" && in >> extensionVersion && extensionVersion == 1) {
            int ready = 0;
            if (!(in >> experiments >> duplicateCandidates >> frontierTargetKind
                     >> ready >> retriesLeft >> retryCut >> retryStart >> cut)) {
                clear();
                return false;
            }
            auto readPresses = [&](std::vector<Press>& list) {
                size_t count = 0;
                if (!(in >> count) || count > 100000) return false;
                list.resize(count);
                for (auto& p : list) {
                    if (!(in >> p.start >> p.length) || p.start < 0 || p.start > 100000000
                        || p.length < 1 || p.length > 100000
                        || p.start > 100000000 - p.length) return false;
                }
                return true;
            };
            if (!readPresses(retryBest) || !readPresses(retryOriginal) || !readPresses(retryForced)) {
                clear();
                return false;
            }
            retryReady = ready != 0;
            retriesLeft = std::clamp(retriesLeft, 0, 2);
            experiments = std::max(0, experiments);
            duplicateCandidates = std::max(0, duplicateCandidates);
            if (!retryReady || retriesLeft == 0) clearRetryCandidate();
            std::string rngMarker;
            if (in >> rngMarker && rngMarker == "RNG") {
                if (!(in >> rng)) rng.seed(1);
            }
        }
        std::string newerMagic;
        int newerVersion = 0;
        if (in >> newerMagic && newerMagic == "GDAI66"
            && in >> newerVersion && newerVersion == 1) {
            if (!(in >> candidateStart >> candidateLength >> candidateMode >> stallEvents)) {
                clear();
                return false;
            }
            size_t count = 0;
            if (!(in >> count) || count > 100000) {
                clear();
                return false;
            }
            released.resize(count);
            for (auto& p : released) {
                if (!(in >> p.start >> p.length) || p.start < 0 || p.start > 100000000
                    || p.length < 1 || p.length > 100000
                    || p.start > 100000000 - p.length) {
                    clear();
                    return false;
                }
            }
            candidateStart = std::max(0, candidateStart);
            candidateLength = std::clamp(candidateLength, 0, 100000);
            candidateMode = std::clamp(candidateMode, 0, 9);
            stallEvents = std::max(0, stallEvents);
        } else {
            in.clear();
        }
        std::string modeMagic;
        int modeVersion = 0;
        if (in >> modeMagic && modeMagic == "GDAI67" && in >> modeVersion && modeVersion == 1) {
            size_t modeCount = 0;
            if (!(in >> modeCount) || modeCount > 100000) { clear(); return false; }
            for (size_t i = 0; i < modeCount; ++i) {
                int value = -1;
                if (!(in >> value)) { clear(); return false; }
                if (i < best.size()) best[i].mode = std::clamp(value, -1, MODE_COUNT - 1);
            }
            if (!(in >> frontierMode >> modeSwitchEventsCount >> frontierTargetMode)) {
                clear(); return false;
            }
            frontierMode = std::clamp(frontierMode, 0, MODE_COUNT - 1);
            modeSwitchEventsCount = std::max(0, modeSwitchEventsCount);
            frontierTargetMode = std::clamp(frontierTargetMode, -1, MODE_COUNT - 1);
        } else {
            in.clear();
        }
        std::string refinementMagic;
        int refinementVersion = 0, active = 0;
        if (in >> refinementMagic && refinementMagic == "GDAI68"
            && in >> refinementVersion >> active >> refinementCenter
                >> refinementCursor >> refinementMode && refinementVersion == 1) {
            refinementActive = active != 0;
            refinementCenter = std::clamp(refinementCenter, 0, 100000000);
            refinementCursor = std::clamp(refinementCursor, 0, 22);
            refinementMode = std::clamp(refinementMode, 0, MODE_COUNT - 1);
            if (refinementCursor >= 22) refinementActive = false;
        } else {
            in.clear();
        }
        std::string driftMagic;
        int driftVersion = 0, driftStreak = 0;
        if (in >> driftMagic && driftMagic == "GDAI69"
            && in >> driftVersion >> driftStreak && driftVersion == 1) {
            baselineDriftStreakCount = std::clamp(driftStreak, 0, 3);
        } else {
            in.clear();
        }
        std::string banditMagic;
        int banditVersion = 0;
        if (in >> banditMagic && banditMagic == "GDAI70" && in >> banditVersion
            && banditVersion == 1) {
            MutationBandit loadedBandit;
            bool validBandit = true;
            for (int mode = 0; mode < MODE_COUNT && validBandit; ++mode) {
                for (int arm = 0; arm < MutationBandit::ARMS; ++arm) {
                    uint32_t count = 0;
                    double sum = 0.0;
                    if (!(in >> count >> sum) || count > 1000000u
                        || !std::isfinite(sum) || sum < 0.0 || sum > static_cast<double>(count) + 1.0e-6) {
                        validBandit = false;
                        break;
                    }
                    loadedBandit.trials[mode][arm] = count;
                    loadedBandit.rewardSums[mode][arm] = sum;
                }
            }
            if (validBandit) mutationBandit = loadedBandit;
            else in.clear(); // discard only the optional portfolio extension
        } else {
            in.clear();
        }
        std::stable_sort(best.begin(), best.end(), [](Press const& a, Press const& b) {
            return a.start < b.start;
        });
        refreshReplayCache();
        return true;
    }

    // v2 progress: death next wentBack beaten count, then 4 numbers per jump.
    bool readOld(std::istream& in) {
        clear();
        int death, next, back, before, resume;
        size_t n = 0;
        if (!(in >> death >> next >> back >> beaten >> n) || n > 100000) {
            clear();
            return false;
        }
        Press p;
        while (best.size() < n && in >> p.start >> p.length >> before >> resume) {
            if (p.start < 0 || p.start > 100000000 || p.length < 1 || p.length > 100000
                || p.start > 100000000 - p.length) {
                clear();
                return false;
            }
            best.push_back(p);
        }
        if (best.size() != n) { clear(); return false; }
        bestStep = std::clamp(death, 0, 100000000);
        std::stable_sort(best.begin(), best.end(), [](Press const& a, Press const& b) {
            return a.start < b.start;
        });
        refreshReplayCache();
        return true;
    }

private:
    struct Seen { int step; Sight key; bool press; };
    std::vector<Press> run, original;
    std::vector<Seen> seen;
    size_t bestCursor = 0;
    int replayUntilStep = 0;
    bool baselineReplayAttempt = false;
    std::set<uint64_t> tried;
    std::mt19937 rng{std::random_device{}()};
    std::vector<Press> forced;
    std::vector<Press> released; // explicit button-up windows overriding all holds
    std::vector<Press> retryBest, retryOriginal, retryForced;
    int retryCut = 0, retryStart = 0, retriesLeft = 0;
    bool retryReady = false;
    int cut = 0;
    int anchorStep = 0;
    int frontierTargetStep = -1;
    int frontierTargetKind = -1;
    int attemptTargetStep = -1;
    int attemptTargetKind = -1;
    int attemptTargetMode = -1;
    int frontierTargetMode = -1;
    int frontierMode = Cube;
    int lastControlMode = -1;
    int modeSwitchReleaseUntil = -1;
    int modeSwitchEventsCount = 0;
    int previousSampleStep = -1;
    float previousSampleX = 0.f;
    float estimatedSpeedPerTick = 0.f;
    float estimatedSpeedVariance = 0.f;
    std::array<float, 7> speedSamples{};
    int speedSampleCount = 0, speedSampleCursor = 0;
    float outlierSpeedCandidate = 0.f;
    int outlierSpeedCount = 0;
    int baselineDriftStreakCount = 0;
    int experiments = 0;
    int duplicateCandidates = 0;
    int candidateStart = 0, candidateLength = 0, candidateMode = 0;
    int candidateControlMode = Cube;
    int candidateOperator = -1;
    int candidateOperatorMode = Cube;
    bool candidateActive = false;
    bool timingRefinementEnabled = true;
    bool refinementActive = false;
    int refinementCenter = -1, refinementCursor = 0, refinementMode = Cube;
    bool refinementPending = false;
    int refinementPendingCursor = -1;
    int motionProbeStep = -1, stagnantWindows = 0;
    float motionProbeX = 0.f;
    int stallPulseStart = -1, stallPulseUntil = -1, stallPulseOffset = 0;
    int stallEvents = 0;
    bool watching = false, held = false, choice = false;
    int brainHoldTicks = 0, brainReleaseTicks = 0;
    bool haveGroundSample = false, previousGrounded = false, jumpWasObserved = false;
    float previousGroundY = 0.f, observedTakeoffY = 0.f;
    int observedJumpStart = -1;
    std::vector<int> sameHeightActions;
    bool lastBrainWasFlying = false;
    int lastBrainMode = Cube;

    void resetSpeedEstimate() {
        estimatedSpeedPerTick = 0.f;
        estimatedSpeedVariance = 0.f;
        speedSamples.fill(0.f);
        speedSampleCount = 0;
        speedSampleCursor = 0;
        outlierSpeedCandidate = 0.f;
        outlierSpeedCount = 0;
    }

    void refreshReplayCache() {
        bestCursor = 0;
        replayUntilStep = bestStep;
        for (auto const& p : best)
            replayUntilStep = std::max(replayUntilStep, p.start + p.length - 1);
    }

    void clearRetryCandidate() {
        retryBest.clear();
        retryOriginal.clear();
        retryForced.clear();
        retryCut = retryStart = retriesLeft = 0;
        retryReady = false;
    }

    void snapshotCandidate() {
        // Kept as a compatibility hook for old call sites/save fields. The
        // learner deliberately does not replay an identical candidate next run.
        clearRetryCandidate();
    }

    int pick(int a, int b) {
        return std::uniform_int_distribution<int>(a, std::max(a, b))(rng);
    }

    bool forcing(int step, int mode) const {
        for (auto const& f : forced)
            if ((f.mode < 0 || f.mode == mode)
                && step >= f.start && step < f.start + f.length) return true;
        return false;
    }

    bool releasing(int step, int mode) const {
        for (auto const& r : released)
            if ((r.mode < 0 || r.mode == mode)
                && step >= r.start && step < r.start + r.length) return true;
        return false;
    }

    uint64_t candidateFingerprint(std::vector<Press> const& candidate,
                                  std::vector<Press> const& pressWindows,
                                  std::vector<Press> const& releaseWindows) const {
        // Hash the *effective* input timeline. An extra press inside an
        // existing continuous hold is not a new experiment; release windows
        // split holds and therefore participate in the schedule itself.
        struct Event { int at; int pressDelta; int releaseDelta; };
        std::vector<Event> events;
        events.reserve((candidate.size() + pressWindows.size() + releaseWindows.size()) * 2);
        auto addPressEvents = [&](std::vector<Press> const& list, bool release) {
            for (auto const& p : list) {
                if (p.length <= 0) continue;
                int start = p.start;
                int finish = p.start + p.length;
                if (release) {
                    events.push_back({start, 0, 1});
                    events.push_back({finish, 0, -1});
                } else {
                    events.push_back({start, 1, 0});
                    events.push_back({finish, -1, 0});
                }
            }
        };
        addPressEvents(candidate, false);
        addPressEvents(pressWindows, false);
        addPressEvents(releaseWindows, true);
        if (events.empty()) return 0xCBF29CE484222325ULL;
        std::sort(events.begin(), events.end(), [](Event const& a, Event const& b) {
            return a.at < b.at;
        });

        std::vector<Press> effective;
        int pressCount = 0;
        int releaseCount = 0;
        int previous = events.front().at;
        size_t index = 0;
        while (index < events.size()) {
            int at = events[index].at;
            if (at > previous && pressCount > 0 && releaseCount == 0) {
                if (!effective.empty() && effective.back().start + effective.back().length == previous)
                    effective.back().length += at - previous;
                else effective.push_back({previous, at - previous});
            }
            int pressDelta = 0, releaseDelta = 0;
            while (index < events.size() && events[index].at == at) {
                pressDelta += events[index].pressDelta;
                releaseDelta += events[index].releaseDelta;
                ++index;
            }
            pressCount = std::max(0, pressCount + pressDelta);
            releaseCount = std::max(0, releaseCount + releaseDelta);
            previous = at;
        }

        uint64_t hash = 0xCBF29CE484222325ULL;
        auto mix = [&](uint64_t value) { hash = (hash ^ value) * 0x100000001B3ULL; };
        mix(static_cast<uint64_t>(effective.size()));
        for (auto const& p : effective) {
            mix(static_cast<uint64_t>(p.start));
            mix(static_cast<uint64_t>(p.length));
        }
        auto mixModes = [&](std::vector<Press> const& list) {
            mix(static_cast<uint64_t>(list.size()));
            for (auto const& p : list) mix(static_cast<uint64_t>(p.mode + 2));
        };
        mixModes(candidate);
        mixModes(pressWindows);
        mixModes(releaseWindows);
        return hash;
    }

    void observeJumpLanding(int step, Sight const& s, int mode) {
        // Cube jump arcs can be judged by same-height landing.
        // A same-height landing is a candidate for removal, not proof that the
        // jump was unnecessary: the next attempt must validate the removal.
        if (mode != Cube || !s.positionKnown) return;
        bool grounded = s.ground();
        if (!haveGroundSample) {
            haveGroundSample = true;
            previousGrounded = grounded;
            if (grounded) previousGroundY = s.worldY;
            return;
        }
        if (previousGrounded && !grounded) {
            observedTakeoffY = previousGroundY;
            observedJumpStart = -1;
            int nearest = 1000000;
            for (auto const& p : best) {
                if (p.mode >= 0 && p.mode != mode) continue;
                int distance = step < p.start ? p.start - step
                    : step >= p.start + p.length ? step - (p.start + p.length - 1) : 0;
                if (distance < nearest && distance <= 48) {
                    nearest = distance;
                    observedJumpStart = p.start;
                }
            }
            jumpWasObserved = true;
        } else if (!previousGrounded && grounded && jumpWasObserved) {
            if (std::abs(s.worldY - observedTakeoffY) <= 5.f && observedJumpStart >= 0) {
                if (std::find(sameHeightActions.begin(), sameHeightActions.end(), observedJumpStart)
                    == sameHeightActions.end()) sameHeightActions.push_back(observedJumpStart);
            }
            jumpWasObserved = false;
            observedJumpStart = -1;
        }
        if (grounded) previousGroundY = s.worldY;
        previousGrounded = grounded;
    }

    void updateTargetEstimate(int step, Sight const& s, bool objectAware) {
        auto target = s.nearestTarget(objectAware);
        float dx = target.dx;
        if (dx >= 0.f && previousSampleStep >= 0 && step > previousSampleStep) {
            float measuredSpeed = (s.worldX - previousSampleX)
                / static_cast<float>(step - previousSampleStep);
            if (measuredSpeed > 0.01f && std::isfinite(measuredSpeed)) {
                // A single frame hitch, camera correction, checkpoint restore,
                // or sampled position discontinuity must not swing the target
                // ETA. Keep a tiny rolling window, use its median as speed, and
                // use median absolute deviation as a robust uncertainty signal.
                bool outlier = estimatedSpeedPerTick > 0.f
                    && measuredSpeed > estimatedSpeedPerTick * 3.5f + 0.5f;
                if (outlier) {
                    // A real speed portal produces a repeated new velocity.
                    // Confirm it with two similar samples; one teleport/hitch
                    // cannot reset the established estimator by itself.
                    float tolerance = std::max(0.5f, outlierSpeedCandidate * 0.20f);
                    if (outlierSpeedCount > 0
                        && std::abs(measuredSpeed - outlierSpeedCandidate) <= tolerance) {
                        outlierSpeedCandidate = 0.5f * (outlierSpeedCandidate + measuredSpeed);
                        ++outlierSpeedCount;
                    } else {
                        outlierSpeedCandidate = measuredSpeed;
                        outlierSpeedCount = 1;
                    }
                    if (outlierSpeedCount >= 2) {
                        speedSamples.fill(0.f);
                        speedSamples[0] = outlierSpeedCandidate;
                        speedSamples[1] = measuredSpeed;
                        speedSampleCount = 2;
                        speedSampleCursor = 2;
                        estimatedSpeedPerTick = 0.5f * (outlierSpeedCandidate + measuredSpeed);
                        estimatedSpeedVariance = 0.f;
                        outlierSpeedCandidate = 0.f;
                        outlierSpeedCount = 0;
                    }
                } else {
                    outlierSpeedCandidate = 0.f;
                    outlierSpeedCount = 0;
                    speedSamples[speedSampleCursor] = measuredSpeed;
                    speedSampleCursor = (speedSampleCursor + 1) % static_cast<int>(speedSamples.size());
                    speedSampleCount = std::min(static_cast<int>(speedSamples.size()), speedSampleCount + 1);
                    std::array<float, 7> sorted = speedSamples;
                    std::sort(sorted.begin(), sorted.begin() + speedSampleCount);
                    float median = sorted[speedSampleCount / 2];
                    if (speedSampleCount % 2 == 0)
                        median = 0.5f * (sorted[speedSampleCount / 2 - 1] + median);
                    std::array<float, 7> deviations{};
                    for (int i = 0; i < speedSampleCount; ++i)
                        deviations[i] = std::abs(sorted[i] - median);
                    std::sort(deviations.begin(), deviations.begin() + speedSampleCount);
                    float mad = deviations[speedSampleCount / 2];
                    if (speedSampleCount % 2 == 0)
                        mad = 0.5f * (deviations[speedSampleCount / 2 - 1] + mad);
                    estimatedSpeedPerTick = estimatedSpeedPerTick > 0.f
                        ? estimatedSpeedPerTick * 0.35f + median * 0.65f : median;
                    estimatedSpeedVariance = mad * 1.4826f; // normal-consistent MAD
                }
                int eta = static_cast<int>(std::lround(dx / estimatedSpeedPerTick));
                // Click timing depends on both object behavior and movement
                // physics. Continuous steering needs earlier lane changes than
                // a tap-to-jump mode; interactive objects are still approached
                // later than lethal collision geometry.
                int lead = 28;
                if (target.kind <= 1) {
                    switch (s.modeId()) {
                        case Ship: lead = 34; break;
                        case Ball: lead = 26; break;
                        case Ufo: lead = 18; break;
                        case Wave: lead = 36; break;
                        case Robot: lead = 26; break;
                        case Spider: lead = 14; break;
                        case Swing: lead = 30; break;
                        default: break;
                    }
                } else if (target.kind <= 3) lead = 18;
                else if (target.kind == 6) lead = 14;
                else lead = 8;
                float relativeUncertainty = estimatedSpeedVariance
                    / std::max(0.05f, estimatedSpeedPerTick);
                int safetyLead = std::clamp(static_cast<int>(std::lround(
                    relativeUncertainty * std::min(eta, 120) * 0.18f)), 0, 12);
                lead += safetyLead;
                // Keep the predicted *decision tick* even after it moves into the past.
                // Clamping it to `step` made the target creep forward as the obstacle
                // approached: once the object entered the nearest grid column, every
                // sample replaced the useful early timing with the current (too-late)
                // tick. The next attempt starts from the beginning, so a past target
                // is still a valid point to mutate in the replayed schedule.
                int proposed = step + eta - lead;
                if (proposed <= step + 480) {
                    attemptTargetStep = proposed;
                    attemptTargetKind = target.kind;
                    attemptTargetMode = s.modeId();
                }
            }
        }
        previousSampleStep = step;
        previousSampleX = s.worldX;
        if (attemptTargetStep >= anchorStep) {
            frontierTargetStep = attemptTargetStep;
            frontierTargetKind = attemptTargetKind;
            frontierTargetMode = attemptTargetMode;
        }
        if (frontierTargetStep >= 0 && step > frontierTargetStep + 48) {
            frontierTargetStep = -1;
            frontierTargetKind = -1;
            frontierTargetMode = -1;
        }
    }

    int nearestAction(int target, int maxDistance, int mode) const {
        int bestIndex = -1;
        int bestDistance = maxDistance + 1;
        for (int i = 0; i < static_cast<int>(best.size()); ++i) {
            if (best[i].mode >= 0 && mode >= 0 && best[i].mode != mode) continue;
            int center = best[i].start + best[i].length / 2;
            if (center < anchorStep) continue;
            int d = std::abs(center - target);
            if (d < bestDistance) {
                bestDistance = d;
                bestIndex = i;
            }
        }
        return bestIndex;
    }

    bool proposeRefinementCandidate(std::vector<Press> const& baselineBest) {
        // Fine-tune the exact action that helped the last accepted improvement.
        // This is a deterministic coordinate-descent pass: timing first, then
        // hold duration. It does not randomly move an unrelated jump elsewhere.
        static constexpr int timeOffsets[] = {12, -12, 6, -6, 3, -3, 1, -1};
        static constexpr int holdLengths[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 120};
        int action = nearestAction(refinementCenter, 480, refinementMode);
        if (action < 0 || action >= static_cast<int>(baselineBest.size())) {
            refinementActive = false;
            return false;
        }
        uint64_t baseline = candidateFingerprint(baselineBest, {}, {});
        while (refinementCursor < 22) {
            int cursor = refinementCursor;
            std::vector<Press> candidate = baselineBest;
            if (cursor < static_cast<int>(std::size(timeOffsets))) {
                candidate[action].start = std::clamp(
                    baselineBest[action].start + timeOffsets[cursor], anchorStep,
                    std::max(anchorStep, bestStep - 1));
                candidateStart = candidate[action].start;
                candidateLength = candidate[action].length;
                candidateMode = 7; // fine timing refinement
            candidateOperator = -1;
            } else {
                int lengthIndex = cursor - static_cast<int>(std::size(timeOffsets));
                candidate[action].length = holdLengths[lengthIndex];
                candidateStart = candidate[action].start;
                candidateLength = candidate[action].length;
                candidateMode = 8; // hold-duration refinement
            candidateOperator = -1;
            }
            candidate[action].mode = refinementMode;
            candidateControlMode = refinementMode;
            uint64_t id = candidateFingerprint(candidate, {}, {});
            if (id == baseline || !tried.insert(id).second) {
                ++duplicateCandidates;
                ++refinementCursor;
                continue;
            }
            best = std::move(candidate);
            original = baselineBest;
            cut = std::max(anchorStep, std::min(refinementCenter, candidateStart) - 2);
            candidateActive = true;
            refinementPending = true;
            refinementPendingCursor = cursor;
            technique = candidateMode == 7 ? "refining a successful jump time"
                                           : "refining a successful hold duration";
            doing = "testing a nearby timing improvement";
            ++experiments;
            snapshotCandidate();
            return true;
        }
        refinementActive = false;
        refinementPending = false;
        refinementPendingCursor = -1;
        return false;
    }

    void proposeCandidate() {
        // v6.6+: every death produces a genuinely different effective control
        // schedule. First split existing long holds with an explicit release;
        // otherwise inject a timed tap around the last known failure point.
        // 240 physics ticks = 1 second. Start with +/-0.1s timing jumps
        // instead of spending early attempts on 1-4 tick nudges, then refine.
        // Positive offsets deliberately test later clicks first.
        static constexpr int offsets[] = {
            24, -24, 48, -48, 72, -72, 96, -96, 120, -120,
            0, 12, -12, 36, -36, 8, -8, 16, -16, 32, -32,
            64, -64, 80, -80, 128, -128, 160, -160, 220, -220, 280, -280,
            360, -360, 420, -420, 480, -480
        };
        static constexpr int durations[] = {
            1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40,
            48, 64, 80, 96, 120, 160, 192, 240
        };

        int target = frontierTargetStep >= anchorStep
            && (frontierTargetMode < 0 || frontierTargetMode == frontierMode)
            ? frontierTargetStep
            : std::max(anchorStep, bestStep - 48);
        int ordinal = experiments;
        int controlMode = std::clamp(frontierMode, 0, MODE_COUNT - 1);
        int action = nearestAction(target, 480, controlMode);
        int phase = std::max(0, stuck - 1);
        bool hasHoldAtTarget = false;
        int coveringIndex = -1;
        for (int i = 0; i < static_cast<int>(best.size()); ++i) {
            auto const& p = best[i];
            if (target >= p.start && target < p.start + p.length) {
                hasHoldAtTarget = true;
                coveringIndex = i;
                break;
            }
        }

        // The experiment mode rotates rather than spending dozens of attempts
        // on a narrow offset sweep. If a long hold covers the frontier, mode 0
        // cuts a release gap into it immediately.
        bool continuousFlight = controlMode == Ship || controlMode == Wave || controlMode == Swing;
        // Do not let the portfolio choose an operator that cannot apply to the
        // current frontier. This prevents an unavailable arm from being selected
        // forever and then silently falling through to a different mutation.
        uint8_t allowedOperators = hasHoldAtTarget ? 0x1Fu
            : action >= 0 ? static_cast<uint8_t>((1u << 1) | (1u << 2) | (1u << 4))
                          : static_cast<uint8_t>(1u << 2);
        int mode = continuousFlight ? 0
            : mutationBandit.chooseMasked(controlMode, rng, allowedOperators);
        const std::vector<Press> baselineBest = best;
        candidateActive = false;
        if (timingRefinementEnabled && refinementActive
            && proposeRefinementCandidate(baselineBest)) {
            return;
        }
        // Claude's requested "only jump when needed" test: if telemetry saw a
        // cube jump return to its takeoff height, try a separate candidate with
        // that exact input removed. Keep it experimental; only accept it if the
        // next run actually improves progress.
        if (controlMode == Cube && !sameHeightActions.empty()) {
            for (auto it = sameHeightActions.begin(); it != sameHeightActions.end();) {
                auto found = std::find_if(baselineBest.begin(), baselineBest.end(),
                    [&](Press const& p) { return p.start == *it && (p.mode < 0 || p.mode == Cube); });
                if (found == baselineBest.end()) { it = sameHeightActions.erase(it); continue; }
                std::vector<Press> reduced = baselineBest;
                int removedStart = found->start;
                reduced.erase(reduced.begin() + std::distance(baselineBest.begin(), found));
                uint64_t id = candidateFingerprint(reduced, {}, {});
                it = sameHeightActions.erase(it);
                if (id != candidateFingerprint(baselineBest, {}, {}) && tried.insert(id).second) {
                    best = std::move(reduced);
                    original = baselineBest;
                    candidateStart = removedStart;
                    candidateLength = found->length;
                    candidateMode = 3;
                    candidateControlMode = Cube;
                    candidateOperator = 4;
                    candidateOperatorMode = Cube;
                    cut = std::max(anchorStep, removedStart - 2);
                    ++experiments;
                    candidateActive = true;
                    technique = "testing removal of a same-height jump";
                    doing = "validating a shorter jump path";
                    snapshotCandidate();
                    return;
                }
            }
        }
        // After several failed retries at the same cube obstacle, test the
        // nearby saved jump with that jump removed entirely. This is important
        // when an earlier random press survived once and was mistakenly kept:
        // tiny timing nudges around the same bad jump are not enough.
        if (controlMode == Cube && stuck >= 3 && action >= 0
            && action < static_cast<int>(baselineBest.size())) {
            std::vector<Press> withoutNearbyJump = baselineBest;
            Press removed = withoutNearbyJump[static_cast<size_t>(action)];
            withoutNearbyJump.erase(withoutNearbyJump.begin() + action);
            uint64_t removalId = candidateFingerprint(withoutNearbyJump, {}, {});
            if (removalId != candidateFingerprint(baselineBest, {}, {})
                && tried.insert(removalId).second) {
                best = std::move(withoutNearbyJump);
                original = baselineBest;
                candidateStart = removed.start;
                candidateLength = removed.length;
                candidateMode = 3;
                candidateControlMode = Cube;
                candidateOperator = 4;
                candidateOperatorMode = Cube;
                cut = std::max(anchorStep, removed.start - 2);
                ++experiments;
                candidateActive = true;
                technique = "testing the route without the repeated jump";
                doing = "checking whether that jump is actually needed";
                snapshotCandidate();
                refreshReplayCache();
                return;
            }
        }

        std::vector<Press> candidate = baselineBest;
        std::vector<Press> onWindows;
        std::vector<Press> offWindows;
        int changedStart = target;
        int changedLength = durations[(ordinal * 3 + phase) % static_cast<int>(std::size(durations))];

        bool unique = false;
        uint64_t baseline = candidateFingerprint(baselineBest, {}, {});
        for (int attempt = 0; attempt < 512 && !unique; ++attempt) {
            candidate = baselineBest;
            onWindows.clear();
            offWindows.clear();
            int j = (ordinal + attempt) % static_cast<int>(std::size(offsets));
            int d = offsets[j] * (1 + (attempt / static_cast<int>(std::size(offsets))));
            d = std::clamp(d, -480, 480);
            changedStart = std::clamp(target + d, anchorStep,
                std::max(anchorStep, bestStep - 1));
            changedLength = durations[(ordinal * 7 + attempt * 5) % static_cast<int>(std::size(durations))];
            int thisMode = (mode + attempt / 3) % 5;

            // Ship/wave/swing use continuous vertical steering, not cube-style
            // taps. Test a genuine hold -> release -> hold control cycle, with
            // mode-specific durations broad enough to change the flight path.
            if (continuousFlight) {
                int holdLength = 12, gapLength = 12, secondLength = 12;
                if (controlMode == Ship) {
                    static constexpr int shipHolds[] = {8, 12, 18, 24, 32, 44, 60, 80, 104, 132, 160, 192};
                    static constexpr int shipGaps[] = {6, 10, 14, 20, 28, 36, 48, 64, 80, 96, 120, 144};
                    holdLength = shipHolds[(ordinal + attempt * 3) % std::size(shipHolds)];
                    gapLength = shipGaps[(ordinal * 5 + attempt * 7) % std::size(shipGaps)];
                    secondLength = shipHolds[(ordinal * 3 + attempt * 5 + 2) % std::size(shipHolds)];
                } else if (controlMode == Wave) {
                    static constexpr int waveHolds[] = {1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32};
                    static constexpr int waveGaps[] = {1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24};
                    holdLength = waveHolds[(ordinal + attempt * 3) % std::size(waveHolds)];
                    gapLength = waveGaps[(ordinal * 5 + attempt * 7) % std::size(waveGaps)];
                    secondLength = waveHolds[(ordinal * 3 + attempt * 5 + 2) % std::size(waveHolds)];
                } else {
                    static constexpr int swingHolds[] = {4, 8, 12, 18, 24, 32, 44, 56, 72, 88, 112, 144};
                    static constexpr int swingGaps[] = {4, 8, 12, 16, 24, 32, 40, 56, 72, 96};
                    holdLength = swingHolds[(ordinal + attempt * 3) % std::size(swingHolds)];
                    gapLength = swingGaps[(ordinal * 5 + attempt * 7) % std::size(swingGaps)];
                    secondLength = swingHolds[(ordinal * 3 + attempt * 5 + 2) % std::size(swingHolds)];
                }
                // Keep the hold and release gap inside the portion of the
                // level that can actually be replayed before the known death
                // frontier. Previously a long hold could place its release
                // *after* bestStep, making the new candidate effectively
                // identical to the old continuous thrust for the entire run.
                // Fit the first hold + release into the available interval,
                // shortening them only when the checkpoint window is small.
                int available = std::max(2, bestStep - anchorStep - 1);
                if (holdLength + gapLength > available) {
                    int holdBudget = std::max(1, available / 2);
                    holdLength = std::min(holdLength, holdBudget);
                    gapLength = std::min(gapLength, std::max(1, available - holdLength));
                }
                int maxStart = std::max(anchorStep, bestStep - holdLength - gapLength - 1);
                changedStart = std::clamp(target + d, anchorStep, maxStart);
                // Always ensure the release begins and ends before the
                // currently-known failure point. That makes every experiment
                // produce a real press->release transition during this attempt.
                if (changedStart + holdLength + gapLength > bestStep - 1)
                    gapLength = std::max(1, bestStep - changedStart - holdLength - 1);
                onWindows.push_back({changedStart, holdLength, controlMode});
                offWindows.push_back({changedStart + holdLength, gapLength, controlMode});
                onWindows.push_back({changedStart + holdLength + gapLength, secondLength, controlMode});
                candidateStart = changedStart;
                candidateLength = holdLength;
                candidateMode = 6;
                candidateOperator = 5;
                candidateOperatorMode = controlMode;
            }
            // If an existing hold covers the target, prefer a release-gap
            // mutation. That changes the actual button state even if adding a
            // new press would simply merge into the old long hold.
            else if ((hasHoldAtTarget || (coveringIndex >= 0 && attempt % 3 == 0))
                && (thisMode == 0 || thisMode == 3)) {
                auto const& hold = baselineBest[coveringIndex];
                int latestUsefulGap = std::max(hold.start + 1,
                    std::min(hold.start + hold.length - 2, bestStep - 24));
                int gapStart = std::clamp(changedStart, hold.start + 1, latestUsefulGap);
                int maxGap = std::max(2, std::min({48, hold.start + hold.length - gapStart,
                    std::max(2, bestStep - gapStart - 1)}));
                int gap = std::clamp(6 + ((ordinal * 7 + attempt * 11) % maxGap), 2, maxGap);
                offWindows.push_back({gapStart, gap, controlMode});
                if (thisMode == 3) {
                    int tapStart = gapStart + gap + 2 + (attempt % 11);
                    onWindows.push_back({tapStart, std::clamp(changedLength, 1, 24), controlMode});
                }
                candidateStart = gapStart;
                candidateLength = gap;
                candidateMode = 0; // release gap
                candidateOperator = thisMode == 3 ? 3 : 0;
                candidateOperatorMode = controlMode;
            } else if (thisMode == 1 && action >= 0 && action < static_cast<int>(candidate.size())) {
                // Move and resize an existing input rather than layering a new
                // press on top of it.
                candidate[action].start = changedStart;
                candidate[action].length = std::clamp(changedLength, 1, 240);
                candidate[action].mode = controlMode;
                candidateStart = changedStart;
                candidateLength = candidate[action].length;
                candidateMode = 1;
                candidateOperator = 1;
                candidateOperatorMode = controlMode;
            } else if (thisMode == 2 || action < 0) {
                // Insert a fresh tap when there is no useful prior input to edit.
                onWindows.push_back({changedStart, std::clamp(changedLength, 1, 48), controlMode});
                candidateStart = changedStart;
                candidateLength = onWindows.back().length;
                candidateMode = 2;
                candidateOperator = 2;
                candidateOperatorMode = controlMode;
            } else if (thisMode == 4 && action >= 0 && action < static_cast<int>(candidate.size())) {
                // Remove the nearby action and test a different short pulse.
                candidate.erase(candidate.begin() + action);
                onWindows.push_back({changedStart, std::clamp(changedLength, 1, 24), controlMode});
                candidateStart = changedStart;
                candidateLength = onWindows.back().length;
                candidateMode = 3;
                candidateOperator = 4;
                candidateOperatorMode = controlMode;
            } else {
                // Paired pulses always contain a release gap. The second press
                // is separately timed so rings/orbs are not treated as holds.
                onWindows.push_back({changedStart, std::clamp(changedLength, 1, 12), controlMode});
                int second = changedStart + onWindows.back().length + 2 + (attempt % 17);
                onWindows.push_back({second, std::clamp(2 + (attempt % 9), 1, 12), controlMode});
                candidateStart = changedStart;
                candidateLength = onWindows.front().length;
                candidateMode = 4;
                candidateOperator = 4;
                candidateOperatorMode = controlMode;
            }

            std::stable_sort(candidate.begin(), candidate.end(), [](Press const& a, Press const& b) {
                return a.start < b.start;
            });
            uint64_t id = candidateFingerprint(candidate, onWindows, offWindows);
            if (id != baseline && tried.insert(id).second) {
                unique = true;
                candidateActive = true;
                candidateControlMode = controlMode;
                forced = onWindows;
                released = offWindows;
                best = candidate;
                cut = std::max(anchorStep, std::min(target, candidateStart) - 2);
                break;
            }
            ++duplicateCandidates;
        }

        // If a pathological save contains only a single immutable input window,
        // use a guaranteed local release pulse. It is still fingerprint-checked.
        if (!unique) {
            int fallbackStart = std::max(anchorStep, target + pick(-360, 360));
            int fallbackLength = pick(2, 24);
            candidate = baselineBest;
            onWindows = {{fallbackStart, fallbackLength, controlMode}};
            offWindows.clear();
            uint64_t id = candidateFingerprint(candidate, onWindows, offWindows);
            for (int n = 0; n < 128 && (id == baseline || tried.contains(id)); ++n) {
                fallbackStart = std::max(anchorStep, target + pick(-480, 480));
                fallbackLength = pick(1, 48);
                onWindows = {{fallbackStart, fallbackLength, controlMode}};
                id = candidateFingerprint(candidate, onWindows, offWindows);
                ++duplicateCandidates;
            }
            if (id != baseline && tried.insert(id).second) {
                unique = true;
                candidateActive = true;
                candidateControlMode = controlMode;
                forced = onWindows;
                released.clear();
                best = candidate;
                candidateStart = fallbackStart;
                candidateLength = fallbackLength;
                candidateMode = 2;
                candidateOperator = continuousFlight ? 5 : 2;
                candidateOperatorMode = controlMode;
                technique = "alternate timing fallback";
            }
        }

        ++experiments;
        if (!unique) {
            candidateActive = false;
            // Do not pretend a duplicate is new. Leave the input released and
            // clearly report that the local timing space needs a wider reset.
            forced.clear();
            released.clear();
            technique = "no new local timing found";
            candidateStart = target;
            candidateLength = 0;
            candidateMode = 5;
            candidateOperator = -1;
        }
        doing = "executing a fresh timing experiment";
        original = baselineBest; // restore baseline if this candidate does not improve progress
        // The candidate schedule is replayed directly by down(); no retry copy
        // is created, so the next attempt must construct a different candidate.
        snapshotCandidate();
    }

    std::vector<Press> mergeSegment(std::vector<Press> const& segment) const {
        if (anchorStep <= 0) return segment;
        std::vector<Press> merged;
        merged.reserve(best.size() + segment.size());
        // Keep the known prefix and clip a hold at the checkpoint boundary.
        for (auto p : best) {
            if (p.start >= anchorStep) continue;
            int end = p.start + p.length;
            if (end > anchorStep) p.length = anchorStep - p.start;
            if (p.length > 0) merged.push_back(p);
        }
        for (auto p : segment) {
            if (p.start + p.length <= anchorStep) continue;
            if (p.start < anchorStep) {
                p.length -= anchorStep - p.start;
                p.start = anchorStep;
            }
            merged.push_back(p);
        }
        std::sort(merged.begin(), merged.end(), [](Press const& a, Press const& b) {
            return a.start < b.start;
        });
        return merged;
    }
};

} // namespace gdai
