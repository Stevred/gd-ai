#include "../src/Search.hpp"
#include <cassert>
#include <cmath>
#include <set>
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


static void testHazardDecisionTargetDoesNotCreepToCollision() {
    Brain brain;
    Search search;
    search.begin(false);
    // A stationary hazard at x=200; the player advances 2 units per tick.
    // Once the hazard is close, its predicted decision tick should remain
    // earlier than the current tick instead of being clamped forward to now.
    for (int step = 0; step <= 80; step += 4) {
        search.down(step, brain, [step] {
            Sight s;
            s.worldX = static_cast<float>(step) * 2.f;
            float dx = 200.f - s.worldX;
            s.add(dx, 0.f, 1);
            return s;
        }, true, true, false);
    }
    assert(search.targetKind() == 1);
    assert(search.targetStep() >= 0);
    assert(search.targetStep() < 80);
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

static void testSearchPersistenceAndRandomState() {
    Brain brain;
    Search a;
    a.best = {{100, 12}, {220, 24}};
    a.bestStep = 260;
    // First failed run unlocks the experiment generator.
    a.begin(false);
    a.end(260, false, brain, -1.f, -1.f, 0);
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

    // The extension preserves the experiment state and RNG state. Both copies
    // should generate the same subsequent candidate sequence after loading.
    for (int attempt = 0; attempt < 6; ++attempt) {
        a.end(260, false, brain, -1.f, -1.f, 0);
        b.end(260, false, brain, -1.f, -1.f, 0);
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
    bool better = search.end(101, false, brain, -1.f, -1.f, 0);
    assert(better);
    assert(search.bestStep == 101);
}

static std::vector<bool> captureAttempt(Search& search, Brain& brain, int lastStep,
                                        bool antiStall = true, bool move = true) {
    std::vector<bool> inputs;
    inputs.reserve(static_cast<size_t>(lastStep + 1));
    for (int step = 0; step <= lastStep; ++step) {
        bool down = search.down(step, brain, [step, move] {
            Sight s;
            s.worldX = move ? static_cast<float>(step) * 2.f : 0.f;
            return s;
        }, false, false, antiStall);
        inputs.push_back(down);
    }
    return inputs;
}

static void testEveryFailureChangesTheEffectiveTiming() {
    Brain brain;
    Search search;
    search.best = {{100, 600}}; // the exact long hold that caused the endless-jump loop
    search.bestStep = 500;
    search.setRandomSeed(12345);

    search.begin(false);
    search.end(500, false, brain, -1.f, -1.f, 0); // first failure opens the experiment search

    std::set<std::vector<bool>> effectiveSchedules;
    std::set<int> candidateStarts;
    for (int attempt = 0; attempt < 12; ++attempt) {
        search.begin(false);
        assert(search.releaseGapCount() >= 1);
        candidateStarts.insert(search.lastCandidateStart());
        auto trace = captureAttempt(search, brain, 500);
        assert(effectiveSchedules.insert(std::move(trace)).second);
        search.end(500, false, brain, -1.f, -1.f, 0);
    }

    // Every failed attempt must feed the game a different press/release trace,
    // not merely increment the experiment counter or add a press inside a hold.
    assert(effectiveSchedules.size() == 12);
    assert(candidateStarts.size() > 1);
}

static void testMotionStallRecovery() {
    Brain brain;
    Search enabled;
    enabled.begin(false);
    auto rescued = captureAttempt(enabled, brain, 220, true, false);
    assert(enabled.motionStallEvents() > 0);
    int transitions = 0;
    for (size_t i = 1; i < rescued.size(); ++i)
        if (rescued[i] != rescued[i - 1]) ++transitions;
    assert(transitions >= 3);

    Search disabled;
    disabled.begin(false);
    (void)captureAttempt(disabled, brain, 220, false, false);
    assert(disabled.motionStallEvents() == 0);
}

static void testSixSixReleasePersistence() {
    Brain brain;
    Search search;
    search.best = {{20, 500}};
    search.bestStep = 400;
    search.setRandomSeed(99);
    search.begin(false);
    search.end(400, false, brain, -1.f, -1.f, 0);
    search.begin(false);
    assert(search.releaseGapCount() > 0);

    std::stringstream buffer;
    search.write(buffer);
    Search restored;
    assert(restored.read(buffer));
    assert(restored.lastCandidateStart() == search.lastCandidateStart());
    assert(restored.lastCandidateLength() == search.lastCandidateLength());
    assert(restored.releaseGapCount() == search.releaseGapCount());
}

static void testTinyPixelCreepDoesNotResetStuckCounter() {
    Brain brain;
    Search search;
    search.bestStep = 100;
    search.begin(false);
    bool oneTickOnly = search.end(101, false, brain, 84.10f, 84.10f, 0);
    assert(!oneTickOnly);
    assert(search.stuck == 1);

    search.begin(false);
    bool meaningfulPercentGain = search.end(102, false, brain, 84.16f, 84.10f, 0);
    assert(meaningfulPercentGain);
    assert(search.stuck == 0);
}

static void testSaveDuringExperimentKeepsAcceptedPath() {
    Brain brain;
    Search search;
    search.best = {{100, 100}};
    search.bestStep = 500;
    search.setRandomSeed(7);

    search.begin(false);
    search.end(500, false, brain, -1.f, -1.f, 0);
    search.begin(false); // experiment 1: a new pulse
    search.end(500, false, brain, -1.f, -1.f, 0);
    search.begin(false); // experiment 2: moves/resizes the old press

    std::stringstream buffer;
    search.write(buffer); // simulate pause/quit while the candidate is in flight
    Search restored;
    assert(restored.read(buffer));
    assert(restored.best.size() == 1);
    assert(restored.best[0].start == 100);
    assert(restored.best[0].length == 100);
}

static void testModeFeaturesAndVisualFlightHints() {
    Sight ship;
    ship.setMotion(Ship, 7.f);
    assert(ship.modeId() == Ship);
    assert(ship.v[MODE_FEATURE_BASE + Ship] == 1);
    assert(ship.v[VELOCITY_FEATURE_BASE + 3] == 1);

    Sight wave;
    wave.setMotion(Wave, -8.f);
    assert(wave.modeId() == Wave);
    assert(wave.v[MODE_FEATURE_BASE + Wave] == 1);
    assert(wave.v[VELOCITY_FEATURE_BASE] == 1);

    // When the forward lane is blocked above, the visual controller chooses
    // downward release; when it is blocked below, it chooses upward thrust.
    Sight blockedAbove;
    blockedAbove.setMotion(Ship, 0.f);
    blockedAbove.add(20.f, 75.f, 1);
    blockedAbove.add(20.f, 45.f, 1);
    blockedAbove.add(20.f, 15.f, 1);
    assert(blockedAbove.flightHint() == -1);

    Sight blockedBelow;
    blockedBelow.setMotion(Ship, 0.f);
    blockedBelow.add(20.f, -105.f, 1);
    blockedBelow.add(20.f, -75.f, 1);
    blockedBelow.add(20.f, -45.f, 1);
    assert(blockedBelow.flightHint() == 1);
}

static void testShipVisualHintDrivesActualInput() {
    Brain brain;
    std::fill(brain.w.begin(), brain.w.end(), 0.f);

    Search climb;
    climb.begin(false);
    bool thrust = climb.down(0, brain, [] {
        Sight s;
        s.setMotion(Ship, 0.f);
        s.worldX = 0.f;
        s.add(20.f, -105.f, 1);
        s.add(20.f, -75.f, 1);
        s.add(20.f, -45.f, 1);
        return s;
    }, true, true, false, Ship);
    assert(thrust);

    Search descend;
    descend.begin(false);
    bool release = descend.down(0, brain, [] {
        Sight s;
        s.setMotion(Ship, 0.f);
        s.worldX = 0.f;
        s.add(20.f, 75.f, 1);
        s.add(20.f, 45.f, 1);
        s.add(20.f, 15.f, 1);
        return s;
    }, true, true, false, Ship);
    assert(!release);
}

static void testLegacyBrainMigration() {
    std::stringstream legacy;
    constexpr size_t oldWeightCount = (LEGACY_INPUTS + 2) * HIDDEN + 1;
    for (size_t i = 0; i < oldWeightCount; ++i) legacy << 0.01f << ' ';
    legacy << "\n1 " << CELLS << " " << CELLS + 2 << " -1\n";

    Brain migrated;
    migrated.readLegacy(legacy);
    assert(migrated.w.size() == static_cast<size_t>((INPUTS + 2) * HIDDEN + 1));
    assert(std::abs(migrated.w[0] - 0.01f) < 0.0001f);
    assert(std::abs(migrated.w[LEGACY_INPUTS + 1] - 0.01f) < 0.0001f);
    assert(migrated.size() == 1);
    Sight learned;
    learned.v[CELLS] = 1;
    assert(std::isfinite(migrated.think(learned)));
}

static void testShipCandidateUsesHoldReleaseHoldCycles() {
    Brain brain;
    Search search;
    search.best = {{100, 500, Ship}};
    search.bestStep = 560;
    search.setRandomSeed(6147);
    search.begin(false);
    for (int step = 0; step <= 560; ++step) {
        search.down(step, brain, [step] {
            Sight s;
            s.setMotion(Ship, 0.f);
            s.worldX = static_cast<float>(step) * 2.f;
            return s;
        }, true, true, false, Ship);
    }
    search.end(560, false, brain, -1.f, -1.f, 0);

    std::set<std::vector<bool>> shipSchedules;
    for (int attempt = 0; attempt < 8; ++attempt) {
        search.begin(false);
        assert(search.currentControlMode() == Ship);
        assert(search.lastCandidateMode() == 6);
        assert(search.releaseGapCount() >= 1);
        assert(search.lastCandidateLength() >= 8);
        std::vector<bool> trace;
        trace.reserve(561);
        for (int step = 0; step <= 560; ++step) {
            bool down = search.down(step, brain, [step] {
                Sight s;
                s.setMotion(Ship, 0.f);
                s.worldX = static_cast<float>(step) * 2.f;
                return s;
            }, true, true, false, Ship);
            trace.push_back(down);
        }
        // The release gap must be reached before the known death frontier;
        // a different candidate label is not enough if the ship never executes it.
        bool sawRelease = false;
        bool sawRepress = false;
        for (size_t tick = 101; tick < trace.size(); ++tick) {
            if (trace[tick - 1] && !trace[tick]) sawRelease = true;
            if (sawRelease && !trace[tick - 1] && trace[tick]) sawRepress = true;
        }
        assert(sawRelease);
        assert(sawRepress);
        assert(shipSchedules.insert(std::move(trace)).second);
        search.end(560, false, brain, -1.f, -1.f, 0);
    }
    assert(shipSchedules.size() == 8);
}

static void testModePortalBreaksLegacyHold() {
    Brain brain;
    Search search;
    search.best = {{0, 40, -1}};
    search.bestStep = 40;
    search.begin(false);
    auto sense = [] { return Sight{}; };
    assert(search.down(0, brain, sense, false, false, false, Cube));
    assert(!search.down(1, brain, sense, false, false, false, Ship));
    assert(!search.down(4, brain, sense, false, false, false, Ship));
    assert(search.modeSwitchEvents() == 1);
}

static void testModeTaggedSaveRoundTrip() {
    Search a;
    a.best = {{10, 4, Ship}, {30, 8, Wave}};
    a.bestStep = 40;
    a.setRandomSeed(22);
    a.begin(false);
    std::stringstream data;
    a.write(data);
    Search b;
    assert(b.read(data));
    assert(b.best.size() == 2);
    assert(b.best[0].mode == Ship);
    assert(b.best[1].mode == Wave);
}


static void testCoarseTimingSweepStartsWithLaterClick() {
    Brain brain;
    Search search;
    search.bestStep = 500;
    search.setRandomSeed(41);
    search.begin(false);
    search.end(500, false, brain, -1.f, -1.f, 0);
    search.begin(false);
    // The first coarse candidate is +24 physics ticks (0.1 seconds) from
    // the default frontier target (bestStep - 24), i.e. a later click.
    assert(search.lastCandidateStart() == 476);
}

static void testSameHeightJumpIsTestedForRemoval() {
    Brain brain;
    Search search;
    search.best = {{8, 3, Cube}};
    search.bestStep = 40;
    search.setRandomSeed(3);
    search.begin(false);
    for (int step = 0; step <= 40; ++step) {
        search.down(step, brain, [step] {
            Sight s;
            s.positionKnown = true;
            s.worldY = 15.f;
            // Four-tick sensing samples: grounded, airborne, then landed
            // back at the same height.
            s.v[CELLS] = (step < 8 || step >= 20) ? 1 : 0;
            s.worldX = static_cast<float>(step) * 1.3f;
            return s;
        }, false, false, false, Cube);
    }
    search.end(40, false, brain, -1.f, -1.f, 0);
    search.begin(false);
    assert(search.lastCandidateMode() == 3);
    assert(search.lastCandidateStart() == 8);
    assert(search.best.empty());
    // Force the neural net to press. The candidate must still replay the
    // deliberately empty schedule, proving the removed jump stays removed.
    brain.w.back() = 100.f;
    bool replayedNoJump = search.down(0, brain, [] {
        Sight s;
        s.positionKnown = true;
        s.v[CELLS] = 1;
        return s;
    }, false, false, false, Cube);
    assert(!replayedNoJump);
}

int main() {
    testNearestTarget();
    testHazardDecisionTargetDoesNotCreepToCollision();
    testBrainPersistence();
    testObjectTimingEstimate();
    testSearchPersistenceAndRandomState();
    testAdaptiveHoldHasReleaseWindows();
    testLegacySaveCompatibility();
    testSmallProgressIsKept();
    testEveryFailureChangesTheEffectiveTiming();
    testMotionStallRecovery();
    testSixSixReleasePersistence();
    testTinyPixelCreepDoesNotResetStuckCounter();
    testSaveDuringExperimentKeepsAcceptedPath();
    testModeFeaturesAndVisualFlightHints();
    testShipVisualHintDrivesActualInput();
    testLegacyBrainMigration();
    testShipCandidateUsesHoldReleaseHoldCycles();
    testModePortalBreaksLegacyHold();
    testModeTaggedSaveRoundTrip();
    testCoarseTimingSweepStartsWithLaterClick();
    testSameHeightJumpIsTestedForRemoval();
    return 0;
}
