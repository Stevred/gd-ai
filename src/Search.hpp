// The learning part of GD AI. Plain C++ with nothing from the game, so it can be tested on its own.
//
// It never presses at random. It keeps a list of jumps that work, and to get past the next
// obstacle it tries one more press at every timing and length, in order. If nothing helps,
// an earlier jump must be the problem, so it goes back and picks a different one.
#pragma once
#include <algorithm>
#include <istream>
#include <ostream>
#include <vector>

namespace gdai {

struct Press {
    int start, length;  // in physics steps (240 per second)
    int before;         // where runs ended before this press was added
    int resume;         // which test to continue with if this press turns out to be a mistake
};

class Search {
public:
    static constexpr int GOOD_GAIN = 30;   // this many steps further means an obstacle was passed
    static constexpr int SMALL_GAIN = 6;   // used only if nothing does better

    std::vector<Press> presses;
    int death = -1;      // where the run made of `presses` ends (-1: not known yet)
    int next = 0;        // number of the test to try next
    int wentBack = 0;    // how often an earlier jump had to be changed
    int mismatches = 0;  // runs that did not repeat the same way
    bool beaten = false;

    Search() { buildTests(); }

    void clear() { *this = Search(); }

    int testCount() const { return static_cast<int>(tests.size()); }

    // Call at the start of an attempt. With `watch`, only the known jumps are played.
    void begin(bool watch) {
        testing = false;
        watching = watch || beaten;
        if (watching || death < 0) return;
        // A limit on the loop, so a hopeless position can never freeze the game
        for (int moves = 0; moves < 10000; ++moves) {
            if (pick()) return;
            exhausted();
        }
    }

    // Should the button be down on this step?
    bool down(int step) const {
        if (testing && step >= trial.start) return step < trial.start + trial.length;
        // the latest press that has started decides; a newer press cuts an older hold short
        for (auto p = presses.rbegin(); p != presses.rend(); ++p) {
            if (step == p->start - 1 && p != presses.rend() - 1) return false;
            if (step >= p->start) return step < p->start + p->length;
        }
        return false;
    }

    // Call when the attempt is over. Returns true if the list of jumps got better.
    bool end(int step, bool completed) {
        if (watching) {
            if (!completed && beaten) { beaten = false; death = step; next = 0; ++mismatches; }
            return false;
        }
        if (completed) {
            if (testing) presses.push_back(trial);
            beaten = true;
            death = step;
            return true;
        }
        if (death < 0) { death = step; return true; }
        if (!testing) return false;
        // Dying before the new press means the known jumps did not repeat exactly
        if (step < trial.start - 1) {
            ++mismatches;
            if (++repeats < 3) { --next; return false; }
        }
        repeats = 0;
        int gain = step - death;
        if (gain >= GOOD_GAIN) {
            accept(trial, step);
            return true;
        }
        if (gain >= SMALL_GAIN && gain > spareGain) {
            spare = trial;
            spareGain = gain;
        }
        return false;
    }

    void write(std::ostream& out) const {
        out << death << ' ' << next << ' ' << wentBack << ' ' << beaten << ' ' << presses.size() << '\n';
        for (auto const& p : presses)
            out << p.start << ' ' << p.length << ' ' << p.before << ' ' << p.resume << '\n';
    }

    bool read(std::istream& in) {
        clear();
        size_t count = 0;
        if (!(in >> death >> next >> wentBack >> beaten >> count) || count > 100000) { clear(); return false; }
        presses.resize(count);
        for (auto& p : presses)
            if (!(in >> p.start >> p.length >> p.before >> p.resume)) { clear(); return false; }
        return true;
    }

private:
    struct Test { int early, length; };  // press `early` steps before the end, for `length` steps
    std::vector<Test> tests;
    Press trial{0, 0, 0, 0}, spare{0, 0, 0, 0};
    int spareGain = 0, repeats = 0;
    bool testing = false, watching = false;

    void buildTests() {
        // the likeliest presses first: close to the obstacle, then further back
        constexpr int bands[][2] = {{3, 150}, {153, 480}};
        for (auto const& band : bands)
            for (int length : {8, 48, 24, 100, 200})
                for (int early = band[0]; early <= band[1]; early += 3)
                    tests.push_back({early, length});
    }

    bool pick() {
        int earliest = presses.empty() ? 1 : presses.back().start + 4;
        while (next < testCount()) {
            Test test = tests[next++];
            int start = death - test.early;
            if (start < earliest) continue;
            trial = {start, test.length, death, next};
            testing = true;
            return true;
        }
        return false;
    }

    void accept(Press press, int reached) {
        presses.push_back(press);
        death = reached;
        next = 0;
        spareGain = 0;
    }

    void exhausted() {
        if (spareGain > 0) {  // take the small step forward that was found
            Press press = spare;
            press.resume = testCount();  // if this is wrong too, go straight further back
            accept(press, press.before + spareGain);
            return;
        }
        if (presses.empty()) { next = 0; return; }
        Press wrong = presses.back();
        presses.pop_back();
        death = wrong.before;
        next = wrong.resume;
        ++wentBack;
    }
};

}  // namespace gdai
