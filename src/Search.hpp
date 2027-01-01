// GD AI 6.6.0 learning engine.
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
    int releaseGapCount() const { return static_cast<int>(released.size()); }
    int lastCandidateStart() const { return candidateStart; }
    int lastCandidateLength() const { return candidateLength; }
    int lastCandidateMode() const { return candidateMode; }
    int motionStallEvents() const { return stallEvents; }
    void setRandomSeed(uint32_t seed) { rng.seed(seed); }

    void begin(bool watch) {
        if (!original.empty()) best = original;
        run.clear();
        seen.clear();
        original.clear();
        watching = watch;
        held = choice = false;
        forced.clear();
        released.clear();
        cut = std::numeric_limits<int>::max();
        attemptTargetStep = -1;
        attemptTargetKind = -1;
        previousSampleStep = -1;
        previousSampleX = 0.f;
        estimatedSpeedPerTick = 0.f;
        brainHoldTicks = 0;
        brainReleaseTicks = 0;
        lastBrainWasFlying = false;
        motionProbeStep = -1;
        motionProbeX = 0.f;
        stagnantWindows = 0;
        stallPulseStart = -1;
        stallPulseUntil = -1;
        stallPulseOffset = 0;
        technique = "following the best path";
        if (watch) {
            clearRetryCandidate();
            return;
        }

        // A failed candidate is never blindly replayed. Each new learning
        // attempt produces a different normalized button schedule.
        clearRetryCandidate();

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
              bool objectAwareTargets = true, bool adaptiveHolds = true,
              bool antiStall = true) {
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

        // Release windows have final priority over ordinary and forced presses.
        // This is what lets an experiment split a long, otherwise endless hold.
        if (releasing(step)) {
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

        if (press && !held) run.push_back({step, 1});
        else if (press && !run.empty()) run.back().length = step - run.back().start + 1;
        held = press;
        return press;
    }

    bool end(int step, bool completed, Brain& brain,
             float progressPercent = -1.f, float previousBestPercent = -1.f,
             int studyBudget = -1) {
        if (watching) return false;
        // Step count alone is not progress: a player can move only a pixel or
        // remain near one obstacle while the timer keeps advancing. When the
        // caller supplies percent, require a meaningful percentage gain before
        // resetting the stuck counter. Legacy/unit-test callers keep step logic.
        bool meaningfulProgress = progressPercent >= 0.f && previousBestPercent >= 0.f
            ? progressPercent >= previousBestPercent + 0.05f
            : step > bestStep;
        bool better = completed
            ? (!beaten || run.size() < (original.empty() ? best : original).size())
            : (!beaten && meaningfulProgress);

        // Every safely observed state is useful, including airborne cube states.
        for (auto const& s : seen) {
            // Only the final 24 physics ticks before a death are treated as
            // ambiguous. The previous 120-tick exclusion threw away half a
            // second of useful safe-state learning on every failed attempt.
            if (completed || s.step < step - 24)
                brain.remember(s.key, s.press, better);
        }
        // Spend more learning time on a section that has resisted repeated
        // attempts, with a firm cap to keep death/attempt transitions responsive.
        brain.study(studyBudget >= 0 ? studyBudget
            : std::clamp(6000 + std::min(stuck, 50) * 240, 6000, 18000));

        if (!original.empty()) {
            best = original;
            original.clear();
        }

        if (better) {
            best = mergeSegment(run);
            bestStep = std::max(bestStep, step);
            stuck = 0;
            tried.clear();
            clearRetryCandidate();
        } else {
            ++stuck;
            // No identical-candidate retry is scheduled in 6.6.0. Legacy retry
            // fields remain readable only for compatibility with 6.5.0 saves.
            clearRetryCandidate();
        }
        if (completed) beaten = true;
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
                if (!(in >> p.start >> p.length) || p.start < 0
                    || p.length < 1 || p.length > 100000) {
                    clear();
                    return false;
                }
            }
            candidateStart = std::max(0, candidateStart);
            candidateLength = std::clamp(candidateLength, 0, 100000);
            candidateMode = std::clamp(candidateMode, 0, 5);
            stallEvents = std::max(0, stallEvents);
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
    int previousSampleStep = -1;
    float previousSampleX = 0.f;
    float estimatedSpeedPerTick = 0.f;
    int experiments = 0;
    int duplicateCandidates = 0;
    int candidateStart = 0, candidateLength = 0, candidateMode = 0;
    int motionProbeStep = -1, stagnantWindows = 0;
    float motionProbeX = 0.f;
    int stallPulseStart = -1, stallPulseUntil = -1, stallPulseOffset = 0;
    int stallEvents = 0;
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
        // Kept as a compatibility hook for old call sites/save fields. 6.6.0
        // deliberately does not replay an identical candidate on the next run.
        clearRetryCandidate();
    }

    int pick(int a, int b) {
        return std::uniform_int_distribution<int>(a, std::max(a, b))(rng);
    }

    bool forcing(int step) const {
        for (auto const& f : forced)
            if (step >= f.start && step < f.start + f.length) return true;
        return false;
    }

    bool releasing(int step) const {
        for (auto const& r : released)
            if (step >= r.start && step < r.start + r.length) return true;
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
        // 6.6.0: every death produces a genuinely different effective control
        // schedule. First split existing long holds with an explicit release;
        // otherwise inject a timed tap around the last known failure point.
        static constexpr int offsets[] = {
            0, -8, 8, -4, 4, -16, 16, -24, 24, -32, 32, -48, 48,
            -64, 64, -80, 80, -96, 96, -128, 128, -160, 160,
            -220, 220, -280, 280, -360, 360, -440, 440
        };
        static constexpr int durations[] = {
            1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40,
            48, 64, 80, 96, 120, 160, 192, 240
        };

        int target = frontierTargetStep >= anchorStep
            ? frontierTargetStep
            : std::max(anchorStep, bestStep - 24);
        int ordinal = experiments;
        int action = nearestAction(target, 480);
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
        int mode = ordinal % 5;
        const std::vector<Press> baselineBest = best;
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
                std::max(anchorStep, bestStep + 240));
            changedLength = durations[(ordinal * 7 + attempt * 5) % static_cast<int>(std::size(durations))];
            int thisMode = (mode + attempt / 3) % 5;

            // If an existing hold covers the target, prefer a release-gap
            // mutation. That changes the actual button state even if adding a
            // new press would simply merge into the old long hold.
            if ((hasHoldAtTarget || (coveringIndex >= 0 && attempt % 3 == 0))
                && (thisMode == 0 || thisMode == 3 || attempt == 0)) {
                auto const& hold = baselineBest[coveringIndex];
                int gapStart = std::clamp(changedStart, hold.start + 1,
                    std::max(hold.start + 1, hold.start + hold.length - 2));
                int maxGap = std::max(2, std::min(48, hold.start + hold.length - gapStart));
                int gap = std::clamp(6 + ((ordinal * 7 + attempt * 11) % maxGap), 2, maxGap);
                offWindows.push_back({gapStart, gap});
                if (thisMode == 3 || ordinal % 2 == 1) {
                    int tapStart = gapStart + gap + 2 + (attempt % 11);
                    onWindows.push_back({tapStart, std::clamp(changedLength, 1, 24)});
                }
                candidateStart = gapStart;
                candidateLength = gap;
                candidateMode = 0; // release gap
            } else if (thisMode == 1 && action >= 0 && action < static_cast<int>(candidate.size())) {
                // Move and resize an existing input rather than layering a new
                // press on top of it.
                candidate[action].start = changedStart;
                candidate[action].length = std::clamp(changedLength, 1, 240);
                candidateStart = changedStart;
                candidateLength = candidate[action].length;
                candidateMode = 1;
            } else if (thisMode == 2 || action < 0) {
                // Insert a fresh tap when there is no useful prior input to edit.
                onWindows.push_back({changedStart, std::clamp(changedLength, 1, 48)});
                candidateStart = changedStart;
                candidateLength = onWindows.back().length;
                candidateMode = 2;
            } else if (thisMode == 4 && action >= 0 && action < static_cast<int>(candidate.size())) {
                // Remove the nearby action and test a different short pulse.
                candidate.erase(candidate.begin() + action);
                onWindows.push_back({changedStart, std::clamp(changedLength, 1, 24)});
                candidateStart = changedStart;
                candidateLength = onWindows.back().length;
                candidateMode = 3;
            } else {
                // Paired pulses always contain a release gap. The second press
                // is separately timed so rings/orbs are not treated as holds.
                onWindows.push_back({changedStart, std::clamp(changedLength, 1, 12)});
                int second = changedStart + onWindows.back().length + 2 + (attempt % 17);
                onWindows.push_back({second, std::clamp(2 + (attempt % 9), 1, 12)});
                candidateStart = changedStart;
                candidateLength = onWindows.front().length;
                candidateMode = 4;
            }

            uint64_t id = candidateFingerprint(candidate, onWindows, offWindows);
            if (id != baseline && tried.insert(id).second) {
                unique = true;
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
            onWindows = {{fallbackStart, fallbackLength}};
            offWindows.clear();
            uint64_t id = candidateFingerprint(candidate, onWindows, offWindows);
            for (int n = 0; n < 128 && (id == baseline || tried.contains(id)); ++n) {
                fallbackStart = std::max(anchorStep, target + pick(-480, 480));
                fallbackLength = pick(1, 48);
                onWindows = {{fallbackStart, fallbackLength}};
                id = candidateFingerprint(candidate, onWindows, offWindows);
                ++duplicateCandidates;
            }
            if (id != baseline && tried.insert(id).second) {
                unique = true;
                forced = onWindows;
                released.clear();
                best = candidate;
                candidateStart = fallbackStart;
                candidateLength = fallbackLength;
                candidateMode = 2;
                technique = "alternate timing fallback";
            }
        }

        ++experiments;
        if (!unique) {
            // Do not pretend a duplicate is new. Leave the input released and
            // clearly report that the local timing space needs a wider reset.
            forced.clear();
            released.clear();
            technique = "no new local timing found";
            candidateStart = target;
            candidateLength = 0;
            candidateMode = 5;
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
