#include "../src/Search.hpp"
#include <cassert>
#include <cmath>
#include <sstream>
#include <string>
#include <vector>

using namespace gdai;

static void testNearestTarget() {
    Sight s;
    s.add(64.f, 0.f, 1);  // hazard
    s.add(24.f, 0.f, 4);  // jump ring, closer than the hazard
    auto target = s.nearestTarget(true);
    assert(target.kind == 4);
    assert(target.dx >= 0.f && target.dx < 40.f);
    assert(s.nearestTarget(false).kind == 1);
    assert(s.nearestHazardDx() >= 40.f);
}

static void testBrainPersistence() {
    Brain a;
    Sight s;
    s.v[CELLS] = 1;
    s.add(40.f, 0.f, 1);
    a.remember(s, true);
    a.remember(Sight{}, false);
    std::stringstream buffer;
    a.write(buffer);

    Brain b;
    b.read(buffer);
    assert(b.size() == a.size());
    assert(std::isfinite(b.think(s)));
}

static void testObjectTimingEstimate() {
    Brain brain;
    Search search;
    search.bestStep = 0;
    search.begin(false);
    for (int step = 0; step <= 24; ++step) {
        search.down(step, brain, [step] {
            Sight s;
            s.worldX = static_cast<float>(step) * 2.f;
            s.add(80.f, 0.f, 4); // jump ring at a stable relative distance
            return s;
        }, true, true);
    }
    assert(search.targetKind() == 4);
    assert(search.targetStep() > 24);

    Search obstacleOnly;
    obstacleOnly.bestStep = 0;
    obstacleOnly.begin(false);
    for (int step = 0; step <= 12; ++step) {
        obstacleOnly.down(step, brain, [step] {
            Sight s;
            s.worldX = static_cast<float>(step) * 2.f;
            s.add(80.f, 0.f, 4);
            return s;
        }, false, true);
    }
    assert(obstacleOnly.targetStep() < 0);
}

static void testSearchPersistenceAndRetryState() {
    Brain brain;
    Search a;
    a.best = {{100, 12}, {220, 24}};
    a.bestStep = 260;
    // First failed run unlocks the experiment generator.
    a.begin(false);
    a.end(260, false, brain);
    a.begin(false);
    assert(a.experimentCount() == 1);

    std::stringstream buffer;
    a.write(buffer);
    Search b;
    assert(b.read(buffer));
    assert(b.bestStep == a.bestStep);
    assert(b.best.size() == a.best.size());
    assert(b.experimentCount() == a.experimentCount());
    assert(b.duplicateCount() == a.duplicateCount());

    // The extension preserves retry state and RNG state. Both copies should
    // generate the same subsequent experiment sequence after loading.
    for (int attempt = 0; attempt < 6; ++attempt) {
        a.end(260, false, brain);
        b.end(260, false, brain);
        a.begin(false);
        b.begin(false);
        assert(a.experimentCount() == b.experimentCount());
        assert(a.best.size() == b.best.size());
        for (size_t i = 0; i < a.best.size(); ++i) {
            assert(a.best[i].start == b.best[i].start);
            assert(a.best[i].length == b.best[i].length);
        }
    }
}

static void testAdaptiveHoldHasReleaseWindows() {
    Brain brain;
    std::fill(brain.w.begin(), brain.w.end(), 0.f);
    brain.w.back() = 100.f; // force the network to choose press on every decision

    Search search;
    search.bestStep = 0;
    search.begin(false);
    int consecutive = 0;
    int maximum = 0;
    int releases = 0;
    for (int step = 0; step < 300; ++step) {
        bool down = search.down(step, brain, [] {
            Sight s;
            s.v[CELLS] = 1;
            return s;
        }, true, true);
        if (down) {
            ++consecutive;
            maximum = std::max(maximum, consecutive);
        } else {
            if (consecutive > 0) ++releases;
            consecutive = 0;
        }
    }
    assert(maximum <= 48);
    assert(releases >= 1);
}

static void testLegacySaveCompatibility() {
    // v6.1 files contain the two-integer tail but no GDAI65 extension.
    std::stringstream oldSix("260 0 1\n100 12\n0\n3\n0 210\n");
    Search six;
    assert(six.read(oldSix));
    assert(six.bestStep == 260);
    assert(six.targetStep() == 210);
    assert(six.targetKind() == -1);

    // Earlier files ended after the stuck counter and remain readable too.
    std::stringstream oldFive("260 0 1\n100 12\n0\n3\n");
    Search five;
    assert(five.read(oldFive));
    assert(five.bestStep == 260);
    assert(five.targetStep() == -1);
}

static void testSmallProgressIsKept() {
    Brain brain;
    Search search;
    search.bestStep = 100;
    search.begin(false);
    bool better = search.end(101, false, brain);
    assert(better);
    assert(search.bestStep == 101);
}

int main() {
    testNearestTarget();
    testBrainPersistence();
    testObjectTimingEstimate();
    testSearchPersistenceAndRetryState();
    testAdaptiveHoldHasReleaseWindows();
    testLegacySaveCompatibility();
    testSmallProgressIsKept();
    return 0;
}
