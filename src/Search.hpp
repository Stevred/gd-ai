// GD AI 6.5.0 learning engine.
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

    struct Target {
        float dx = -1.f;
        int kind = -1;
    };

    // Find the closest gameplay object in the visible grid. The first seven
    // classes are useful timing targets: solids/hazards and objects that react
    // to player input (pads, rings, and dash rings). Portals are observed by the
    // neural input but are not treated as click targets because they activate
    // on contact without a jump press.
    Target nearestTarget(bool includeInteractive = true) const {
        int nearestCol = GRID_W;
        int nearestKind = -1;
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
                        nearestPriority = priority;
                    }
                }
            }
            if (nearestCol == col) break;
        }
        if (nearestKind < 0) return {};
        return {std::max(0.f, nearestCol * 20.f - 2.f), nearestKind};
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
            if (!(in >> x) || !std::isfinite(x) || std::abs(x) > 1000.f) {
                *this = Brain();
                teachSpikes();
                return;
            }
        }
        int press, i;
        while (in >> press) {
            Sight s;
            bool terminated = false;
            while (in >> i) {
                if (i < 0) { terminated = true; break; }
                if (i < INPUTS) s.v[i] = 1;
            }
            if (!terminated) break; // ignore a truncated final lesson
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
    int targetStep() const { return frontierTargetStep; }
    int targetKind() const { return frontierTargetKind; }
    int targetInTicks(int currentStep) const {
        return frontierTargetStep < 0 ? -1 : frontierTargetStep - currentStep;
    }
    int experimentCount() const { return experiments; }
    int duplicateCount() const { return duplicateCandidates; }

    void begin(bool watch) {
        if (!original.empty()) best = original;
        run.clear();
        seen.clear();
        original.clear();
        watching = watch;
        held = choice = false;
        forced.clear();
        cut = std::numeric_limits<int>::max();
        attemptTargetStep = -1;
        attemptTargetKind = -1;
        previousSampleStep = -1;
        previousSampleX = 0.f;
        estimatedSpeedPerTick = 0.f;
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
    bool down(int step, Brain& brain, Sense sense,
              bool objectAwareTargets = true, bool adaptiveHolds = true) {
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
                updateTargetEstimate(step, key, objectAwareTargets);
                seen.push_back({step, key, press});
            }
        } else {
            if (step % 4 == 0 && brainReleaseTicks == 0) {
                Sight key = sense();
                updateTargetEstimate(step, key, objectAwareTargets);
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
                    if (adaptiveHolds) {
                        // Each group of failed attempts expands the tested hold
                        // window. This avoids both the old infinite hold and a
                        // fixed short limit that could never learn long controls.
                        int growth = std::min(stuck, 40) * 6;
                        maxHold = std::min(lastBrainWasFlying ? 360 : 240,
                            (lastBrainWasFlying ? 120 : 48) + growth);
                    }
                    if (brainHoldTicks >= maxHold) {
                        press = false;
                        choice = false;
                        brainHoldTicks = 0;
                        brainReleaseTicks = adaptiveHolds
                            ? 4 + std::min(stuck / 5, 8) : 4;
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
            : (!beaten && step > bestStep);

        // Every safely observed state is useful, including airborne cube states.
        for (auto const& s : seen) {
            // Only the final 24 physics ticks before a death are treated as
            // ambiguous. The previous 120-tick exclusion threw away half a
            // second of useful safe-state learning on every failed attempt.
            if (completed || s.step < step - 24)
                brain.remember(s.key, s.press, better);
        }
        // Spend more learning time on a section that has resisted repeated
        // attempts, with a firm cap to keep death/retry transitions responsive.
        brain.study(std::clamp(6000 + std::min(stuck, 50) * 240, 6000, 18000));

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
        // Keep the historical two-integer tail readable, but reinterpret its
        // second value as the current object target tick. The GDAI65 extension
        // below is optional, so older save files remain valid.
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
                    if (!(in >> p.start >> p.length) || p.start < 0
                        || p.length < 1 || p.length > 100000) return false;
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
    int frontierTargetStep = -1;
    int frontierTargetKind = -1;
    int attemptTargetStep = -1;
    int attemptTargetKind = -1;
    int previousSampleStep = -1;
    float previousSampleX = 0.f;
    float estimatedSpeedPerTick = 0.f;
    int experiments = 0;
    int duplicateCandidates = 0;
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

    uint64_t candidateFingerprint(int strategy, int start, int length,
                                  int secondStart, int action) const {
        std::vector<Press> candidate = best;
        std::vector<Press> extras = forced;

        if (strategy == 3) {
            extras.push_back({start, std::max(4, length / 2)});
            extras.push_back({secondStart, length});
        } else if (strategy == 5 && action >= 0 && candidate.size() > 1) {
            candidate.erase(candidate.begin() + action);
        } else if ((strategy == 4 || strategy == 6) && action >= 0) {
            candidate[action].start = start;
            candidate[action].length = length;
            if (strategy == 6) extras.push_back({secondStart, std::max(4, length / 2)});
        } else if (strategy == 7) {
            extras.push_back({start, 4});
            extras.push_back({secondStart, 4});
        } else if (strategy == 8 && action >= 0) {
            candidate[action].length = std::max(4, candidate[action].length / 2);
            extras.push_back({secondStart, 4});
        } else if (action >= 0 && strategy <= 2) {
            candidate[action].start = start;
            candidate[action].length = length;
        } else {
            extras.push_back({start, length});
        }

        candidate.insert(candidate.end(), extras.begin(), extras.end());
        std::sort(candidate.begin(), candidate.end(), [](Press const& a, Press const& b) {
            if (a.start != b.start) return a.start < b.start;
            return a.length < b.length;
        });

        // Adjacent/overlapping intervals create one continuous button hold, so
        // normalize them before hashing to avoid counting equivalent schedules
        // as different experiments.
        std::vector<Press> normalized;
        normalized.reserve(candidate.size());
        for (auto const& p : candidate) {
            if (p.length <= 0) continue;
            if (!normalized.empty()
                && p.start <= normalized.back().start + normalized.back().length) {
                int end = std::max(normalized.back().start + normalized.back().length,
                    p.start + p.length);
                normalized.back().length = end - normalized.back().start;
            } else {
                normalized.push_back(p);
            }
        }

        uint64_t hash = 0xCBF29CE484222325ULL;
        auto mix = [&](uint64_t value) { hash = (hash ^ value) * 0x100000001B3ULL; };
        mix(static_cast<uint64_t>(normalized.size()));
        for (auto const& p : normalized) {
            mix(static_cast<uint64_t>(p.start));
            mix(static_cast<uint64_t>(p.length));
        }
        return hash;
    }

    void updateTargetEstimate(int step, Sight const& s, bool objectAware) {
        auto target = s.nearestTarget(objectAware);
        float dx = target.dx;
        if (dx >= 0.f && previousSampleStep >= 0 && step > previousSampleStep) {
            float measuredSpeed = std::abs(s.worldX - previousSampleX)
                / static_cast<float>(step - previousSampleStep);
            if (measuredSpeed > 0.01f) {
                estimatedSpeedPerTick = estimatedSpeedPerTick <= 0.f
                    ? measuredSpeed
                    : estimatedSpeedPerTick * 0.65f + measuredSpeed * 0.35f;
                int eta = static_cast<int>(std::lround(dx / estimatedSpeedPerTick));
                // Hazards and blocks need an earlier decision; interactive pads
                // and rings are generally activated much closer to contact.
                int lead = target.kind <= 1 ? 28
                    : target.kind <= 3 ? 18
                    : target.kind == 6 ? 14 : 8;
                int proposed = std::max(step, step + eta - lead);
                if (proposed <= step + 480) {
                    attemptTargetStep = proposed;
                    attemptTargetKind = target.kind;
                }
            }
        }
        previousSampleStep = step;
        previousSampleX = s.worldX;
        if (attemptTargetStep >= anchorStep) {
            frontierTargetStep = attemptTargetStep;
            frontierTargetKind = attemptTargetKind;
        }
        if (frontierTargetStep >= 0 && step > frontierTargetStep + 48) {
            frontierTargetStep = -1;
            frontierTargetKind = -1;
        }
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
        // First sweep timings in small increments, then broaden the search and
        // rotate through structurally different path experiments.
        static constexpr int offsets[] = {
            0, -2, 2, -4, 4, -6, 6, -8, 8, -12, 12,
            -16, 16, -24, 24, -32, 32, -48, 48, -64, 64,
            -80, 80, -96, 96, -120, 120, -144, 144
        };
        static constexpr int lengths[] = {
            4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96,
            120, 160, 192, 240
        };

        int target = frontierTargetStep >= anchorStep
            ? frontierTargetStep
            : std::max(anchorStep, bestStep - 36);
        int phase = std::max(0, stuck - 1);
        int strategy = 1;
        int proposedStart = target;
        int proposedLength = 12;

        if (phase < 64) {
            int offsetIndex = phase % static_cast<int>(std::size(offsets));
            int wave = phase / static_cast<int>(std::size(offsets));
            int scale = 1 + wave / 2;
            proposedStart = target + offsets[offsetIndex] * scale;
            proposedLength = lengths[(phase / 2) % static_cast<int>(std::size(lengths))];
            technique = "fine-to-wide object timing";
        } else {
            int group = (phase - 64) / 8;
            strategy = 2 + group % 7; // longer, paired, move, remove, rewrite, pulse, release
            technique = strategy == 2 ? "adaptive longer holds"
                : strategy == 3 ? "two-input combinations"
                : strategy == 4 ? "moving a previous input"
                : strategy == 5 ? "removing a failed input"
                : strategy == 6 ? "rewriting the local path"
                : strategy == 7 ? "short pulse combinations"
                : "shortening a held input";
            proposedStart = target + pick(-180, 96);
            proposedLength = strategy == 2 ? pick(48, 240)
                : lengths[pick(0, static_cast<int>(std::size(lengths)) - 1)];
        }

        proposedStart = std::clamp(proposedStart, anchorStep,
            std::max(anchorStep, bestStep + 180));
        int action = nearestAction(target, strategy >= 4 ? 420 : 220);
        int spacing = pick(12, 48);
        int secondStart = proposedStart + spacing;

        // Hash the normalized button schedule, not the attempt number or the
        // generator phase. This catches semantically identical schedules even
        // when they were produced by two different experiment strategies.
        bool unique = false;
        for (int retry = 0; retry < 128; ++retry) {
            uint64_t id = candidateFingerprint(strategy, proposedStart, proposedLength,
                secondStart, action);
            if (tried.insert(id).second) {
                unique = true;
                break;
            }
            ++duplicateCandidates;
            int delta = (retry / 2 + 1) * 2;
            proposedStart = std::clamp(target + ((retry % 2) ? -delta : delta), anchorStep,
                std::max(anchorStep, bestStep + 180));
            proposedLength = lengths[(phase + retry + 1) % static_cast<int>(std::size(lengths))];
            if (strategy == 2) proposedLength = std::max(48, proposedLength);
            secondStart = proposedStart + spacing;
        }
        if (!unique) {
            // Some strategies (for example deleting the same one remaining
            // press) cannot be made unique by shifting a parameter they do not
            // use. Switch to a pulse pair at a fresh position instead.
            strategy = 7;
            technique = "alternate pulse route";
            action = -1;
            proposedLength = 4;
            for (int retry = 0; retry < 256; ++retry) {
                proposedStart = std::clamp(target + pick(-240, 180), anchorStep,
                    std::max(anchorStep, bestStep + 180));
                secondStart = proposedStart + pick(12, 72);
                uint64_t id = candidateFingerprint(strategy, proposedStart,
                    proposedLength, secondStart, action);
                if (tried.insert(id).second) {
                    unique = true;
                    break;
                }
                ++duplicateCandidates;
            }
        }
        ++experiments;

        if (strategy == 3) {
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
                forced.push_back({secondStart, std::max(4, proposedLength / 2)});
                cut = std::max(anchorStep, std::min(cut, secondStart));
            }
            snapshotCandidate();
            return;
        }

        if (strategy == 7) {
            // Two taps with a genuine release gap are useful for orbs/rings and
            // for modes where an uninterrupted hold is a poor control pattern.
            forced.push_back({proposedStart, 4});
            forced.push_back({secondStart, 4});
            cut = std::max(anchorStep, proposedStart);
            snapshotCandidate();
            return;
        }

        if (strategy == 8 && action >= 0) {
            original = best;
            int oldStart = best[action].start;
            best[action].length = std::max(4, best[action].length / 2);
            // Use the candidate's new target tick for the follow-up tap so the
            // second half of this experiment really changes when it is executed.
            forced.push_back({secondStart, 4});
            cut = std::max(anchorStep, oldStart - 2);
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
