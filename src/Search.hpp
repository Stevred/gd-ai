// GD AI 6.1.0 learning engine.
// A level is learned as a sequence of button intervals. When progress stalls,
// the search concentrates on the last known hazard instead of blindly changing
// a random point in the whole run.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <istream>
#include <iterator>
#include <limits>
#include <map>
#include <ostream>
#include <random>
#include <set>
#include <vector>

namespace gdai {

constexpr int GRID_W = 12;
constexpr int GRID_H = 7;
constexpr int OBJECT_KINDS = 10; // distinct collision, pad, orb, dash, and portal behaviors
constexpr int CELLS = GRID_W * GRID_H * OBJECT_KINDS;
constexpr int PLAYER_INPUTS = 6;
constexpr int INPUTS = CELLS + PLAYER_INPUTS;
constexpr int HIDDEN = 32;

struct Sight {
    std::array<uint8_t, INPUTS> v{};
    // Runtime-only position. It is intentionally not part of the neural input or
    // the saved lesson key; it is used to estimate how many ticks remain to a hazard.
    float worldX = 0.f;

    void add(float dx, float dy, int kind) {
        if (kind < 0 || kind >= OBJECT_KINDS) return;
        int col = static_cast<int>((dx + 10.f) / 20.f);
        int row = static_cast<int>((dy + 105.f) / 30.f);
        if (dx >= -10.f && col >= 0 && col < GRID_W && row >= 0 && row < GRID_H)
            v[(row * GRID_W + col) * OBJECT_KINDS + kind] = 1;
    }

    bool ground() const { return v[CELLS] != 0; }
    bool flying() const { return v[CELLS + 2] != 0; }

    // Distance to the nearest obstacle in game units. Solid blocks matter just
    // as much as spikes for timing: a block can kill the player even though it
    // is not classified by Geometry Dash as a Hazard object.
    float nearestHazardDx() const {
        int nearest = GRID_W;
        for (int row = 0; row < GRID_H; ++row) {
            for (int col = 0; col < GRID_W; ++col) {
                int base = (row * GRID_W + col) * OBJECT_KINDS;
                if (v[base] || v[base + 1])
                    nearest = std::min(nearest, col);
            }
        }
        return nearest == GRID_W ? -1.f : std::max(0.f, nearest * 20.f - 2.f);
    }
};

// One shared network learns what layouts tend to require. The 6.0 input
// shape is stored in brain6.txt so an older brain4.txt is never overwritten.
struct Brain {
    std::vector<float> w = std::vector<float>((INPUTS + 2) * HIDDEN + 1);
    std::vector<Sight> lessons[2]; // 0: wait, 1: press
    std::map<std::array<uint8_t, INPUTS>, bool> known;
    std::mt19937 rng{1};

    Brain() {
        for (auto& x : w)
            x = std::uniform_real_distribution<float>(-0.1f, 0.1f)(rng);
    }

    size_t size() const { return lessons[0].size() + lessons[1].size(); }

    float think(Sight const& s, int target = -1) {
        // The sensory grid is sparse: a player normally sees only a handful of
        // active cells. Collect them once instead of scanning the full grid for
        // every neuron. This also keeps the larger v6 object vocabulary quick.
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
        float p = 1.f / (1.f + std::exp(-out));
        if (target < 0) return p;

        float step = 0.045f * (target - p);
        w.back() += step;
        for (int j = 0; j < HIDDEN; ++j) {
            float* in = &w[j * (INPUTS + 2)];
            float back = step * in[INPUTS + 1] * (1.f - h[j] * h[j]);
            in[INPUTS + 1] += step * h[j];
            in[INPUTS] += back;
            for (int k = 0; k < activeCount; ++k) in[active[k]] += back;
        }
        return p;
    }

    void remember(Sight const& s, bool press, bool proven = false) {
        auto old = known.find(s.v);
        if (old != known.end()) {
            if (!proven || old->second == press) return;
            std::erase_if(lessons[old->second], [&](Sight const& o) { return o.v == s.v; });
        }
        known[s.v] = press;
        auto& list = lessons[press ? 1 : 0];
        if (list.size() < 5000) {
            list.push_back(s);
            return;
        }
        auto& slot = list[rng() % list.size()];
        known.erase(slot.v);
        slot = s;
    }

    void study(int times) {
        for (int i = 0; i < times; ++i) {
            auto& list = lessons[i & 1];
            if (!list.empty()) think(list[rng() % list.size()], i & 1);
        }
    }

    // Initial bias: test a broad range of distances and spike groupings.
    void teachSpikes() {
        for (int count = 1; count <= 4; ++count) {
            for (int dx = 0; dx < 240; dx += 2) {
                Sight s;
                s.v[CELLS] = 1;
                for (int i = 0; i < count; ++i)
                    s.add(dx + 28.f * i, 0.f, 1);
                // The target band is intentionally broad; actual level outcomes
                // refine it during play rather than hard-coding one perfect frame.
                remember(s, dx >= 28 - 4 * count && dx <= 112 - 10 * count);
            }
        }
        study(45000);
    }

    void write(std::ostream& out) const {
        for (float x : w) out << x << ' ';
        for (int press = 0; press < 2; ++press) {
            for (auto const& s : lessons[press]) {
                out << '\n' << press;
                for (int i = 0; i < INPUTS; ++i)
                    if (s.v[i]) out << ' ' << i;
                out << " -1";
            }
        }
    }

    void read(std::istream& in) {
        for (auto& x : w) {
            if (!(in >> x)) {
                *this = Brain();
                teachSpikes();
                return;
            }
        }
        int press, i;
        while (in >> press) {
            Sight s;
            while (in >> i && i >= 0)
                if (i < INPUTS) s.v[i] = 1;
            remember(s, press != 0);
        }
    }
};

struct Press { int start, length; }; // 240 physics ticks per second

class Search {
public:
    std::vector<Press> best;
    int bestStep = 0;
    int stuck = 0;
    bool beaten = false;
    char const* doing = "starting";
    char const* technique = "none yet";
    float wait = 0.5f, jump = 0.5f;

    void clear() { *this = Search(); }

    void setAnchor(int step) { anchorStep = std::max(0, step); }
    int getAnchor() const { return anchorStep; }

    void begin(bool watch) {
        if (!original.empty()) best = original;
        run.clear();
        seen.clear();
        original.clear();
        watching = watch;
        held = choice = false;
        forced.clear();
        cut = std::numeric_limits<int>::max();
        attemptHazardTarget = -1;
        previousSampleStep = -1;
        previousSampleX = 0.f;
        brainHoldTicks = 0;
        brainReleaseTicks = 0;
        lastBrainWasFlying = false;
        technique = "following the best path";
        if (watch) {
            clearRetryCandidate();
            return;
        }

        // Repeat a promising candidate twice before moving on. The exact input
        // sequence is restored, so these are genuine repeat attempts rather than
        // two new random guesses that only look similar.
        if (retryReady && retriesLeft > 0) {
            best = retryBest;
            original = retryOriginal;
            forced = retryForced;
            cut = retryCut;
            --retriesLeft;
            technique = "retrying a promising path";
            return;
        }

        if (beaten && !best.empty()) {
            original = best;
            int i = pick(0, static_cast<int>(best.size()) - 1);
            if (pick(0, 1)) {
                int oldStart = best[i].start;
                best.erase(best.begin() + i);
                cut = std::max(anchorStep, oldStart - 2);
                technique = "removing an unnecessary input";
            } else {
                int oldStart = best[i].start;
                best[i].start = std::max(anchorStep, best[i].start + pick(-8, 8));
                best[i].length = std::clamp(best[i].length + pick(-8, 24), 1, 240);
                cut = std::max(anchorStep, std::min(oldStart, best[i].start) - 2);
                technique = "optimising the winning path";
            }
            snapshotCandidate();
            return;
        }

        if (stuck == 0) {
            cut = std::max(anchorStep, bestStep - 240);
            technique = "reading the next section";
            return;
        }

        proposeCandidate();
    }

    template <class Sense>
    bool down(int step, Brain& brain, Sense sense) {
        bool press = false;
        // best is the complete, known input schedule up to bestStep. Earlier
        // versions stopped replaying that schedule at `cut` and asked the neural
        // net to decide again, so edited timings were saved but never executed.
        // Replaying the candidate schedule makes every timing/hold/removal edit
        // real. Neural exploration is reserved for the section beyond the frontier.
        int replayUntil = bestStep;
        for (auto const& p : best)
            replayUntil = std::max(replayUntil, p.start + p.length - 1);
        bool knownPath = watching || beaten || step <= replayUntil;
        if (knownPath) {
            doing = beaten ? "replaying the winning path" : "replaying the candidate path";
            for (auto const& p : best) {
                if (step >= p.start && step < p.start + p.length) {
                    press = true;
                    break;
                }
            }
            if (forcing(step)) {
                press = true;
                doing = "testing a new input";
            }
            if (step % 4 == 0) {
                Sight key = sense();
                updateHazardEstimate(step, key);
                seen.push_back({step, key, press});
            }
        } else {
            if (step % 4 == 0 && brainReleaseTicks == 0) {
                Sight key = sense();
                updateHazardEstimate(step, key);
                jump = brain.think(key);
                wait = 1.f - jump;
                choice = jump > 0.5f;
                lastBrainWasFlying = key.flying();
                doing = choice ? "memory says press" : "memory says wait";

                // An unfamiliar state should be explored, not interpreted as a
                // confident instruction to wait. Increase exploration as the
                // learner gets stuck, while retaining confident learned choices.
                float uncertainty = 1.f - std::abs(jump - 0.5f) * 2.f;
                float exploreRate = std::clamp(
                    0.16f + uncertainty * 0.58f + std::min(stuck, 40) * 0.004f,
                    0.16f, 0.84f);
                if (pick(0, 999) < static_cast<int>(exploreRate * 1000.f)) {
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
                    int maxHold = lastBrainWasFlying ? 180 : 48;
                    if (brainHoldTicks >= maxHold) {
                        press = false;
                        choice = false;
                        brainHoldTicks = 0;
                        brainReleaseTicks = 4;
                        doing = "breaking a repeated hold";
                    }
                } else {
                    brainHoldTicks = 0;
                }
            }

            if (forcing(step)) {
                press = true;
                doing = "testing a new input";
            }
        }

        if (press && !held) run.push_back({step, 1});
        else if (press && !run.empty()) run.back().length = step - run.back().start + 1;
        held = press;
        return press;
    }

    bool end(int step, bool completed, Brain& brain) {
        if (watching) return false;
        bool better = completed
            ? (!beaten || run.size() < (original.empty() ? best : original).size())
            : (!beaten && step > bestStep + 2);

        // Every safely observed state is useful, including airborne cube states.
        for (auto const& s : seen) {
            if (completed || s.step < step - 120)
                brain.remember(s.key, s.press, better);
        }
        // Spend more learning time on a section that has resisted repeated
        // attempts, with a firm cap to keep death/retry transitions responsive.
        brain.study(std::clamp(4800 + stuck * 160, 4800, 12000));

        if (!original.empty()) {
            best = original;
            original.clear();
        }

        if (better) {
            best = mergeSegment(run);
            bestStep = step;
            stuck = 0;
            tried.clear();
            clearRetryCandidate();
        } else {
            ++stuck;
            // If the attempt died well before the candidate's changed section,
            // repeating it cannot teach anything. Otherwise keep its two retries.
            if (retryReady && (step < retryStart - 120 || retriesLeft == 0))
                clearRetryCandidate();
        }
        if (completed) beaten = true;
        return better;
    }

    void write(std::ostream& out) const {
        out << bestStep << ' ' << beaten << ' ' << best.size() << '\n';
        for (auto const& p : best) out << p.start << ' ' << p.length << '\n';
        out << tried.size() << '\n';
        for (auto id : tried) out << id << '\n';
        out << stuck << '\n';
        // Optional v6 tail; read() still accepts the original v5 layout.
        out << anchorStep << ' ' << frontierHazardStep << '\n';
    }

    bool read(std::istream& in) {
        clear();
        size_t n = 0;
        if (!(in >> bestStep >> beaten >> n) || n > 100000) {
            clear();
            return false;
        }
        best.resize(n);
        for (auto& p : best) {
            if (!(in >> p.start >> p.length) || p.start < 0 || p.length < 1 || p.length > 100000) {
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
        if (!(in >> anchorStep >> frontierHazardStep)) {
            anchorStep = 0;
            frontierHazardStep = -1;
        }
        anchorStep = std::max(0, anchorStep);
        stuck = std::max(0, stuck);
        return true;
    }

    // v2 progress: death next wentBack beaten count, then 4 numbers per jump.
    void readOld(std::istream& in) {
        clear();
        int death, next, back, before, resume;
        size_t n = 0;
        if (!(in >> death >> next >> back >> beaten >> n) || n > 100000) {
            clear();
            return;
        }
        Press p;
        while (best.size() < n && in >> p.start >> p.length >> before >> resume)
            best.push_back(p);
        bestStep = std::max(death, 0);
    }

private:
    struct Seen { int step; Sight key; bool press; };
    std::vector<Press> run, original;
    std::vector<Seen> seen;
    std::set<uint64_t> tried;
    std::mt19937 rng{std::random_device{}()};
    std::vector<Press> forced;
    std::vector<Press> retryBest, retryOriginal, retryForced;
    int retryCut = 0, retryStart = 0, retriesLeft = 0;
    bool retryReady = false;
    int cut = 0;
    int anchorStep = 0;
    int frontierHazardStep = -1;
    int attemptHazardTarget = -1;
    int previousSampleStep = -1;
    float previousSampleX = 0.f;
    bool watching = false, held = false, choice = false;
    int brainHoldTicks = 0, brainReleaseTicks = 0;
    bool lastBrainWasFlying = false;

    void clearRetryCandidate() {
        retryBest.clear();
        retryOriginal.clear();
        retryForced.clear();
        retryCut = retryStart = retriesLeft = 0;
        retryReady = false;
    }

    void snapshotCandidate() {
        retryBest = best;
        retryOriginal = original;
        retryForced = forced;
        retryCut = cut;
        retryStart = cut;
        retriesLeft = 2;
        retryReady = true;
    }

    int pick(int a, int b) {
        return std::uniform_int_distribution<int>(a, std::max(a, b))(rng);
    }

    bool forcing(int step) const {
        for (auto const& f : forced)
            if (step >= f.start && step < f.start + f.length) return true;
        return false;
    }

    void updateHazardEstimate(int step, Sight const& s) {
        float dx = s.nearestHazardDx();
        if (previousSampleStep >= 0 && step > previousSampleStep && dx >= 0.f) {
            float speedPerTick = std::abs(s.worldX - previousSampleX) / static_cast<float>(step - previousSampleStep);
            if (speedPerTick > 0.01f) {
                int eta = static_cast<int>(std::lround(dx / speedPerTick));
                int proposed = std::max(anchorStep, step + eta - 32);
                // Prefer a hazard estimate close to the current frontier. Very distant
                // hazards are kept as observations, not used to rewrite the whole path.
                if (proposed <= step + 360) attemptHazardTarget = proposed;
            }
        }
        previousSampleStep = step;
        previousSampleX = s.worldX;
        if (attemptHazardTarget >= anchorStep)
            frontierHazardStep = attemptHazardTarget;
    }

    int nearestAction(int target, int maxDistance) const {
        int bestIndex = -1;
        int bestDistance = maxDistance + 1;
        for (int i = 0; i < static_cast<int>(best.size()); ++i) {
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

    void proposeCandidate() {
        // Resolve a fine-to-wide timing sweep around the last hazard estimate.
        // The early offsets are close together; later sweeps widen the window.
        static constexpr int offsets[] = {
            0, -2, 2, -4, 4, -6, 6, -8, 8, -12, 12,
            -16, 16, -24, 24, -32, 32, -48, 48, -64, 64,
            -80, 80, -96, 96, -120, 120, -144, 144
        };
        static constexpr int lengths[] = {4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 120, 160, 192, 240};

        int target = frontierHazardStep >= anchorStep
            ? frontierHazardStep
            : std::max(anchorStep, bestStep - 36);
        int phase = stuck - 1;
        int strategy = 1;
        int proposedStart = target;
        int proposedLength = 12;

        if (phase < 64) {
            int offsetIndex = phase % static_cast<int>(std::size(offsets));
            int wave = phase / static_cast<int>(std::size(offsets));
            int scale = 1 + wave / 2;
            proposedStart = target + offsets[offsetIndex] * scale;
            proposedLength = lengths[(phase / 2) % static_cast<int>(std::size(lengths))];
            technique = "hazard timing sweep";
        } else {
            int group = (phase - 64) / 10;
            strategy = 2 + group % 5;
            technique = strategy == 2 ? "longer hold tests"
                : strategy == 3 ? "two-input combinations"
                : strategy == 4 ? "moving an earlier input"
                : strategy == 5 ? "removing a failed input"
                : "rewriting the local path";
            proposedStart = target + pick(-180, 90);
            proposedLength = strategy == 2 ? pick(36, 180)
                : lengths[pick(0, static_cast<int>(std::size(lengths)) - 1)];
        }

        proposedStart = std::clamp(proposedStart, anchorStep, std::max(anchorStep, bestStep + 120));
        int action = nearestAction(target, strategy >= 4 ? 420 : 220);

        // Record candidate identity, and nudge duplicate proposals outward so
        // the search does not silently repeat a previously tested timing.
        for (int retry = 0; retry < 80; ++retry) {
            uint64_t id = 0xCBF29CE484222325ULL;
            auto mix = [&](uint64_t value) { id = (id ^ value) * 0x100000001B3ULL; };
            mix(static_cast<uint64_t>(strategy));
            mix(static_cast<uint64_t>(phase));
            mix(static_cast<uint64_t>(proposedStart));
            mix(static_cast<uint64_t>(proposedLength));
            mix(static_cast<uint64_t>(action + 1));
            if (tried.insert(id).second) break;
            proposedStart = std::clamp(proposedStart + (retry % 2 ? 4 : -4), anchorStep,
                std::max(anchorStep, bestStep + 120));
            proposedLength = std::min(240, proposedLength + 4);
        }

        if (strategy == 3) {
            // Two presses are tested together for sections where one jump alone
            // is insufficient (for example, closely spaced obstacles).
            int secondStart = std::min(bestStep + 100, proposedStart + pick(18, 60));
            forced.push_back({proposedStart, std::max(4, proposedLength / 2)});
            forced.push_back({secondStart, proposedLength});
            cut = std::max(anchorStep, std::min(proposedStart, secondStart));
            snapshotCandidate();
            return;
        }

        if (strategy == 5 && action >= 0 && best.size() > 1) {
            original = best;
            int oldStart = best[action].start;
            best.erase(best.begin() + action);
            cut = std::max(anchorStep, oldStart - 2);
            snapshotCandidate();
            return;
        }

        if ((strategy == 4 || strategy == 6) && action >= 0) {
            original = best;
            int oldStart = best[action].start;
            best[action].start = proposedStart;
            best[action].length = proposedLength;
            cut = std::max(anchorStep, std::min(oldStart, proposedStart) - 2);
            if (strategy == 6) {
                int secondStart = std::min(bestStep + 100, proposedStart + pick(18, 60));
                forced.push_back({secondStart, std::max(4, proposedLength / 2)});
                cut = std::max(anchorStep, std::min(cut, secondStart));
            }
            snapshotCandidate();
            return;
        }

        if (action >= 0 && strategy <= 2) {
            original = best;
            int oldStart = best[action].start;
            best[action].start = proposedStart;
            best[action].length = proposedLength;
            cut = std::max(anchorStep, std::min(oldStart, proposedStart) - 2);
        } else {
            forced.push_back({proposedStart, proposedLength});
            cut = std::max(anchorStep, proposedStart);
        }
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
