// The learning part of GD AI. Plain C++, so it can be tested without the game.
// Brain: one memory for every level: in a given situation, did pressing or waiting survive?
// Search: one level's best path. Every attempt changes something and keeps what is better.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <istream>
#include <ostream>
#include <random>
#include <set>
#include <unordered_map>
#include <vector>

namespace gdai {

// A moment described twice: in detail, and roughly so it carries over to new places
struct Key { uint64_t exact, rough; };

struct Brain {
    // per situation: waited and lived, waited and died, pressed and lived, pressed and died
    std::unordered_map<uint64_t, std::array<uint32_t, 4>> table;
    // uses the detailed memory once it has 3 tries, until then the rough one
    float score(Key key, bool press) const {
        auto it = table.find(key.exact);
        if (it == table.end() || it->second[press * 2] + it->second[press * 2 + 1] < 3)
            it = table.find(key.rough);
        if (it == table.end()) return 0.5f;
        float good = it->second[press * 2], bad = it->second[press * 2 + 1];
        return (good + 1.f) / (good + bad + 2.f);
    }
    void learn(Key key, bool press, bool lived) {
        ++table[key.exact][press * 2 + !lived];
        ++table[key.rough][press * 2 + !lived];
    }
    void write(std::ostream& out) const {
        for (auto const& [k, v] : table)
            out << k << ' ' << v[0] << ' ' << v[1] << ' ' << v[2] << ' ' << v[3] << '\n';
    }
    void read(std::istream& in) {
        uint64_t k; std::array<uint32_t, 4> v;
        while (in >> k >> v[0] >> v[1] >> v[2] >> v[3]) table[k] = v;
    }
};

struct Press { int start, length; };  // in physics steps (240 per second)

class Search {
public:
    std::vector<Press> best;
    int bestStep = 0, stuck = 0;
    bool beaten = false;
    char const* doing = "starting";
    float wait = 0.5f, jump = 0.5f;  // what memory last said

    void clear() { *this = Search(); }

    void begin(bool watch) {
        if (!original.empty()) best = original;  // an abandoned attempt changes nothing
        run.clear(); seen.clear(); original.clear();
        watching = watch;
        held = choice = false;
        skip = -1;
        forced = {-1, 0};
        cut = 1 << 30;
        if (watch) return;
        if (beaten && !best.empty()) {  // can it win with one jump fewer?
            int i = pick(0, static_cast<int>(best.size()) - 1);
            original = best;
            if (pick(0, 1)) skip = i;
            else best[i].start = std::max(0, best[i].start + pick(-12, 12));
            return;
        }
        int window = 120 + std::min(stuck * 8, 960);
        for (int i = 0; i < 100; ++i) {
            cut = std::max(0, bestStep - pick(40, window));
            if (stuck > 30 && pick(0, 7) == 0) cut = pick(0, bestStep);  // rethink an early part
            int const lengths[] = {4, 8, 24, 48, 120};
            forced = {pick(cut, std::max(cut, bestStep) + 30), lengths[pick(0, 4)]};
            uint64_t id = (uint64_t(cut) << 40) ^ (uint64_t(forced.start) << 10) ^ forced.length;
            if (tried.insert(id).second) return;  // never the same experiment twice
        }
        tried.clear();
    }

    // Should the button be down? `sense` describes the situation and is only called when needed.
    template <class Sense>
    bool down(int step, Brain const& brain, Sense sense) {
        bool press = false;
        if (watching || beaten || step < cut) {
            doing = beaten ? "running the winning path" : "following my best path";
            for (int i = 0; i < static_cast<int>(best.size()); ++i)
                if (i != skip && step >= best[i].start && step < best[i].start + best[i].length)
                    press = true;
            if (step % 4 == 0) seen.push_back({step, sense(), press});
        } else {
            if (step % 4 == 0) {
                Key key = sense();
                wait = brain.score(key, false);
                jump = brain.score(key, true);
                choice = jump > wait + 0.03f;
                doing = choice ? "memory says jump" : "memory says wait";
                if (pick(0, 99) == 0) { choice = !choice; doing = "curious, trying the opposite"; }
                seen.push_back({step, key, choice});
            }
            press = choice;
            if (step >= forced.start && step < forced.start + forced.length) {
                press = true;
                doing = "testing a new jump";
            }
        }
        if (press && !held) run.push_back({step, 1});
        else if (press) run.back().length = step - run.back().start + 1;
        held = press;
        return press;
    }

    // Call when the attempt is over. Returns true if the path got better.
    bool end(int step, bool completed, Brain& brain) {
        for (auto const& s : seen) {
            bool died = !completed && s.step > step - 60;
            // replayed moments were already learned, so only count new ground and crashes
            if (died || completed || s.step >= std::min(cut, bestStep)) brain.learn(s.key, s.press, !died);
        }
        bool better = completed ? (!beaten || run.size() < (original.empty() ? best : original).size()) : (!beaten && step > bestStep + 2);
        if (watching && !completed) beaten = false;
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
    }
    bool read(std::istream& in) {
        clear();
        size_t n = 0;
        if (!(in >> bestStep >> beaten >> n) || n > 100000) { clear(); return false; }
        best.resize(n);
        for (auto& p : best)
            if (!(in >> p.start >> p.length)) { clear(); return false; }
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
    struct Seen { int step; Key key; bool press; };
    std::vector<Press> run, original;
    std::vector<Seen> seen;
    std::set<uint64_t> tried;
    std::mt19937 rng{std::random_device{}()};
    Press forced{-1, 0};
    int cut = 0, skip = -1;
    bool watching = false, held = false, choice = false;
    int pick(int a, int b) { return std::uniform_int_distribution<int>(a, std::max(a, b))(rng); }
};

}  // namespace gdai
