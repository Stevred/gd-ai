// The learning part of GD AI. Plain C++, so it can be tested without the game.
// Brain: one memory for every level: in a given situation, did pressing or waiting survive?
// Search: one level's best path. Every attempt changes something and keeps what is better.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <istream>
#include <map>
#include <ostream>
#include <random>
#include <set>
#include <unordered_map>
#include <vector>

namespace gdai {

// The layout as the AI sees it: 12 columns x 7 rows of blocks, hazards, pads/orbs, plus the player
constexpr int CELLS = 12 * 7 * 3, INPUTS = CELLS + 6, HIDDEN = 24;
struct Sight {
    std::array<uint8_t, INPUTS> v{};
    void add(float dx, float dy, int kind) {  // distance from the player, in game units
        int col = static_cast<int>((dx + 10) / 20), row = static_cast<int>((dy + 105) / 30);
        if (dx >= -10 && col < 12 && dy >= -105 && row >= 0 && row < 7) v[(row * 12 + col) * 3 + kind] = 1;
    }
    bool ground() const { return v[CELLS]; }
    bool flying() const { return v[CELLS + 2]; }
};

// One small neural network shared by every level, and the moments it has studied
struct Brain {
    std::vector<float> w = std::vector<float>((INPUTS + 2) * HIDDEN + 1);
    std::vector<Sight> lessons[2];  // 0: waited, 1: jumped
    std::map<std::array<uint8_t, INPUTS>, bool> known;
    std::mt19937 rng{1};

    Brain() { for (auto& x : w) x = std::uniform_real_distribution<float>(-0.1f, 0.1f)(rng); }
    size_t size() const { return lessons[0].size() + lessons[1].size(); }

    // chance of jumping; with a target it also learns from it
    float think(Sight const& s, int target = -1) {
        float h[HIDDEN], out = w.back();
        for (int j = 0; j < HIDDEN; ++j) {
            float* in = &w[j * (INPUTS + 2)];
            float sum = in[INPUTS];
            for (int i = 0; i < INPUTS; ++i) if (s.v[i]) sum += in[i];
            h[j] = std::tanh(sum);
            out += h[j] * in[INPUTS + 1];
        }
        float p = 1.f / (1.f + std::exp(-out));
        if (target < 0) return p;
        float step = 0.05f * (target - p);
        w.back() += step;
        for (int j = 0; j < HIDDEN; ++j) {
            float* in = &w[j * (INPUTS + 2)];
            float back = step * in[INPUTS + 1] * (1 - h[j] * h[j]);
            in[INPUTS + 1] += step * h[j];
            in[INPUTS] += back;
            for (int i = 0; i < INPUTS; ++i) if (s.v[i]) in[i] += back;
        }
        return p;
    }
    // `proven` moments come from a better run and may overrule an older lesson
    void remember(Sight const& s, bool press, bool proven = false) {
        auto old = known.find(s.v);
        if (old != known.end()) {
            if (!proven || old->second == press) return;
            std::erase_if(lessons[old->second], [&](Sight const& o) { return o.v == s.v; });
        }
        known[s.v] = press;
        auto& list = lessons[press];
        if (list.size() < 3000) { list.push_back(s); return; }
        auto& slot = list[rng() % list.size()];
        known.erase(slot.v);
        slot = s;
    }
    void study(int times) {  // equal practice at jumping and waiting
        for (int i = 0; i < times; ++i) {
            auto& list = lessons[i & 1];
            if (!list.empty()) think(list[rng() % list.size()], i & 1);
        }
    }
    // what it is taught before it has played: jump when spikes are close
    void teachSpikes() {
        for (int spikes = 1; spikes <= 3; ++spikes)
            for (int dx = 0; dx < 240; dx += 3) {
                Sight s;
                s.v[CELLS] = 1;
                for (int i = 0; i < spikes; ++i) s.add(dx + 30.f * i, 0, 1);
                remember(s, dx >= 45 - 5 * spikes && dx <= 105 - 15 * spikes);
            }
        study(30000);
    }
    void write(std::ostream& out) const {
        for (float x : w) out << x << ' ';
        for (int press = 0; press < 2; ++press)
            for (auto const& s : lessons[press]) {
                out << '\n' << press;
                for (int i = 0; i < INPUTS; ++i) if (s.v[i]) out << ' ' << i;
                out << " -1";
            }
    }
    void read(std::istream& in) {
        for (auto& x : w)
            if (!(in >> x)) { *this = Brain(); teachSpikes(); return; }  // damaged file
        int press, i;
        while (in >> press) {
            Sight s;
            while (in >> i && i >= 0) if (i < INPUTS) s.v[i] = 1;
            remember(s, press != 0);
        }
    }
};

struct Press { int start, length; };  // in physics steps (240 per second)

class Search {
public:
    std::vector<Press> best;
    int bestStep = 0, stuck = 0;
    bool beaten = false;
    char const* doing = "starting";
    char const* technique = "none yet";
    float wait = 0.5f, jump = 0.5f;  // what memory last said

    void clear() { *this = Search(); }

    void begin(bool watch) {
        if (!original.empty()) best = original;  // an abandoned attempt changes nothing
        run.clear(); seen.clear(); original.clear();
        watching = watch;
        held = choice = false;
        skip = -1;
        forced.clear();
        technique = "following the path";
        cut = 1 << 30;
        if (watch) return;
        if (beaten && !best.empty()) {  // can it win with one jump fewer?
            int i = pick(0, static_cast<int>(best.size()) - 1);
            original = best;
            if (pick(0, 1)) skip = i;
            else best[i].start = std::max(0, best[i].start + pick(-12, 12));
            return;
        }
        if (stuck == 0) {  // read the layout and play it on sight
            cut = std::max(0, bestStep - 240);
            technique = "sight reading";
            return;
        }
        // first, every timing before the crash in order, short jumps then long holds
        if (stuck < 200) {
            int early = 3 + 3 * (stuck * 37 % 100);  // spread out, so tries look different
            cut = std::max(0, bestStep - early);
            forced.push_back({cut, stuck <= 100 ? 8 : 48});
            technique = "trying every timing";
            return;
        }
        // still stuck: switch to another technique every 25 attempts
        int kind = (stuck - 200) / 25 % 6;
        char const* names[] = {"one new jump", "two new jumps", "long holds",
            "rethinking further back", "moving an old jump", "dropping an old jump"};
        technique = names[kind];
        int window = 120 + std::min(stuck * 8, 960);
        for (int i = 0; i < 200; ++i) {
            forced.clear();
            skip = -1;
            if (!original.empty()) { best = original; original.clear(); }
            cut = std::max(0, bestStep - pick(40, window));
            if (kind == 3) cut = pick(0, bestStep);
            int const lengths[] = {4, 8, 24, 48, 120};
            for (int n = 0; n < (kind == 1 ? 2 : 1); ++n) {
                int length = kind == 2 ? 24 * pick(5, 20) : lengths[pick(0, 4)];
                forced.push_back({pick(cut, std::max(cut, bestStep) + 30), length});
            }
            uint64_t id = kind;
            if (kind >= 4 && !best.empty()) {
                int n = pick(0, static_cast<int>(best.size()) - 1);
                cut = std::max(cut, best[n].start + best[n].length + 30);
                if (kind == 4) {
                    original = best;
                    best[n].start = std::max(0, best[n].start + pick(-24, 24));
                    id = id * 1000003 + best[n].start;
                } else skip = n;
                id = id * 1000003 + n;
            }
            // memory must not jump before the jump being tested
            if (kind < 4)
                for (int n = 0; n < static_cast<int>(forced.size()); ++n)
                    cut = n ? std::min(cut, forced[n].start) : forced[n].start;
            for (auto const& p : forced) id = (id * 1000003 + p.start) * 1000003 + p.length;
            if (tried.insert(id).second) return;  // it failed before: pick something else
        }
        tried.clear();
    }

    // Should the button be down? `sense` describes the situation and is only called when needed.
    template <class Sense>
    bool down(int step, Brain& brain, Sense sense) {
        bool press = false;
        if (watching || beaten || step < cut) {
            doing = beaten ? "running the winning path" : "following my best path";
            for (int i = 0; i < static_cast<int>(best.size()); ++i)
                if (i != skip && step >= best[i].start && step < best[i].start + best[i].length)
                    press = true;
            if (forcing(step)) { press = true; doing = "testing a new jump"; }
            if (step % 4 == 0) seen.push_back({step, sense(), press});
        } else {
            if (step % 4 == 0) {
                Sight key = sense();
                jump = brain.think(key);
                wait = 1 - jump;
                choice = jump > 0.5f;
                doing = choice ? "memory says jump" : "memory says wait";
                // curious now and then, but not about things that clearly failed
                if (pick(0, 99) == 0 && (choice ? wait : jump) > 0.2f) {
                    choice = !choice;
                    doing = "curious, trying the opposite";
                }
                seen.push_back({step, key, choice});
            }
            press = choice;
            if (forcing(step)) { press = true; doing = "testing a new jump"; }
        }
        if (press && !held) run.push_back({step, 1});
        else if (press) run.back().length = step - run.back().start + 1;
        held = press;
        return press;
    }

    // Call when the attempt is over. Returns true if the path got better.
    bool end(int step, bool completed, Brain& brain) {
        if (watching) return false;  // watching never changes what was learned
        bool better = completed ? (!beaten || run.size() < (original.empty() ? best : original).size())
                                : (!beaten && step > bestStep + 2);
        // keep what was survived; the last half second before a crash teaches nothing
        for (auto const& s : seen)
            if ((completed || s.step < step - 120) && (s.key.ground() || s.key.flying()))
                brain.remember(s.key, s.press, better);
        brain.study(600);
        if (!original.empty()) { best = original; original.clear(); }
        if (better) { best = run; bestStep = step; stuck = 0; tried.clear(); }
        else ++stuck;
        if (completed) beaten = true;
        return better;
    }

    void write(std::ostream& out) const {
        auto const& best = original.empty() ? this->best : original;
        out << bestStep << ' ' << beaten << ' ' << best.size() << '\n';
        for (auto const& p : best) out << p.start << ' ' << p.length << '\n';
        out << tried.size() << '\n';
        for (auto id : tried) out << id << '\n';
        out << stuck << '\n';
    }
    bool read(std::istream& in) {
        clear();
        size_t n = 0;
        if (!(in >> bestStep >> beaten >> n) || n > 100000) { clear(); return false; }
        best.resize(n);
        for (auto& p : best)
            if (!(in >> p.start >> p.length)) { clear(); return false; }
        uint64_t id;
        if (in >> n)  // experiments that already failed (not in 2.2 files)
            while (n-- > 0 && in >> id) tried.insert(id);
        if (!(in >> stuck)) stuck = 0;  // so failed timings are not repeated after a restart
        return true;
    }
    // progress saved by version 2.0: death next wentBack beaten count, then 4 numbers per jump
    void readOld(std::istream& in) {
        clear();
        int death, next, back, before, resume;
        size_t n = 0;
        if (!(in >> death >> next >> back >> beaten >> n) || n > 100000) { clear(); return; }
        Press p;
        while (best.size() < n && in >> p.start >> p.length >> before >> resume) best.push_back(p);
        bestStep = std::max(death, 0);
    }

private:
    struct Seen { int step; Sight key; bool press; };
    std::vector<Press> run, original;
    std::vector<Seen> seen;
    std::set<uint64_t> tried;
    std::mt19937 rng{std::random_device{}()};
    std::vector<Press> forced;
    int cut = 0, skip = -1;
    bool forcing(int step) const {
        for (auto const& f : forced)
            if (step >= f.start && step < f.start + f.length) return true;
        return false;
    }
    bool watching = false, held = false, choice = false;
    int pick(int a, int b) { return std::uniform_int_distribution<int>(a, std::max(a, b))(rng); }
};

}  // namespace gdai
