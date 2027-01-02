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


static void testSavedPathKeepsNeutralWaitForOtherMode() {
    Brain brain;
    // Force the neural net to press. The saved route's only action belongs to
    // ship mode, but the cube section before the portal is a known released
    // interval and must not fall back to a fresh neural decision.
    brain.w.back() = 100.f;
    Search search;
    search.best = {{80, 5, Ship}};
    search.bestStep = 120;
    search.begin(false);
    assert(search.isBaselineReplay());
    for (int step = 0; step < 80; ++step) {
        bool down = search.down(step, brain, [] { return Sight{}; }, false, false, false, Cube);
        assert(!down);
    }
    // Mode transitions intentionally include a short release interval. Once it
    // expires, the saved ship action must execute at its recorded tick.
    assert(!search.down(80, brain, [] { return Sight{}; }, false, false, false, Ship));
    assert(!search.down(83, brain, [] { return Sight{}; }, false, false, false, Ship));
    assert(search.down(84, brain, [] { return Sight{}; }, false, false, false, Ship));
}

static void testBestPathFingerprint() {
    Search search;
    search.best = {{12, 4, Cube}, {80, 8, Ship}};
    search.bestStep = 100;
    const auto first = search.bestFingerprint();
    search.begin(false);
    assert(search.bestFingerprint() == first);

    Search different;
    different.best = {{12, 4, Cube}, {80, 9, Ship}};
    different.bestStep = 100;
    assert(different.bestFingerprint() != first);
}


static void testCorruptReleaseWindowIsRejected() {
    // GDAI66 is an append-only save extension. Reject intervals whose end
    // would exceed the allowed tick range rather than allowing integer overflow
    // to poison the replay cursor.
    std::mt19937 rng{1};
    std::ostringstream rngState;
    rngState << rng;
    std::stringstream damaged(
        "0 0 0\n"          // bestStep, beaten, best count
        "0\n"              // tried count
        "0\n"              // stuck
        "0 -1\n"           // anchor and target step
        "GDAI65 1 0 0 -1 0 0 0 0 0\n"
        "0\n0\n0\n"      // legacy retry lists
        "RNG\n" + rngState.str() + "\n"
        "GDAI66 1 0 0 0 0\n"
        "1\n99999999 10\n" // overflows the accepted tick range
    );
    Search search;
    assert(!search.read(damaged));
}

static void testBrainPersistence() {
    Brain a;
    Sight s;
    s.v[CELLS] = 1;
    s.add(40.f, 0.f, 1);
    a.remember(s, true, true);
    a.remember(Sight{}, false);
    a.rng.seed(123456u);
    auto expectedRng = a.rng;
    auto nextRandom = expectedRng();
    std::stringstream buffer;
    a.write(buffer);

    Brain b;
    b.read(buffer);
    assert(b.rng() == nextRandom);
    assert(b.size() == a.size());
    assert(b.confirmedSize() == 1);
    assert(b.think(s) > 0.98f);
    assert(b.recallKind() == 2);
    Sight nearby = s;
    nearby.add(80.f, 30.f, 0);
    assert(b.think(nearby) > 0.5f);
    assert(b.recallKind() == 1); // fuzzy index is rebuilt from the saved lessons
    assert(std::isfinite(b.think(Sight{})));
}


static void testNearbySpatialShiftSightReading() {
    Brain brain;
    Sight learned;
    learned.v[CELLS] = 1;
    learned.setMotion(Cube, 0.f);
    learned.add(44.f, 0.f, 1);
    brain.remember(learned, true, true);

    // The same hazard is now one grid column farther away. This is a common
    // difference between camera samples; it should be recognised as a nearby
    // pattern, not treated as a wholly unrelated state.
    Sight shifted = learned;
    int oldCell = (3 * GRID_W + 2) * OBJECT_KINDS + 1;
    int newCell = (3 * GRID_W + 3) * OBJECT_KINDS + 1;
    shifted.v[oldCell] = 0;
    shifted.v[newCell] = 1;
    float decision = brain.think(shifted);
    assert(brain.recallKind() == 1);
    assert(brain.recallConfidence() > 0.30f);
    assert(decision > 0.5f);

    // Similar geometry in a different movement mode must never transfer.
    shifted.setMotion(Ship, 0.f);
    brain.think(shifted);
    assert(brain.recallKind() == 0);
}

static void testProvenMemorySurvivesBucketChurn() {
    Brain brain;
    Sight proven;
    proven.v[CELLS] = 1;
    proven.setMotion(Cube, 0.f);
    proven.add(44.f, 0.f, 1);
    brain.remember(proven, true, true);

    // Add more than one bucket's recall capacity of newer unproven states.
    // All keep the same nearest target/mode bucket but vary distant geometry.
    for (int value = 0; value < 100; ++value) {
        Sight state = proven;
        for (int bit = 0; bit < 7; ++bit) {
            if ((value >> bit) & 1) {
                int slot = bit * 4 + (value % 4);
                int row = slot / 40;
                int col = 8 + (slot / 10) % 4;
                int kind = slot % 10;
                state.v[(row * GRID_W + col) * OBJECT_KINDS + kind] = 1;
            }
        }
        // Ensure uniqueness even for values sharing the same seven-bit code.
        int uniqueSlot = value % 280;
        state.v[(uniqueSlot / 40 * GRID_W + 8 + (uniqueSlot / 10) % 4)
            * OBJECT_KINDS + uniqueSlot % 10] = 1;
        brain.remember(state, true, false);
    }

    uint32_t baseBucket = Brain::memoryBucket(proven);
    auto found = brain.bucketIndex[1].find(baseBucket);
    assert(found != brain.bucketIndex[1].end());
    assert(found->second.size() <= Brain::MAX_RECALLS_PER_BUCKET);
    assert(std::find(found->second.begin(), found->second.end(), size_t{0})
        != found->second.end());

    Sight shifted = proven;
    shifted.v[(3 * GRID_W + 2) * OBJECT_KINDS + 1] = 0;
    shifted.v[(3 * GRID_W + 3) * OBJECT_KINDS + 1] = 1;
    brain.think(shifted);
    assert(brain.recallKind() == 1);
    assert(brain.recallConfidence() > 0.30f);
}


static void testWeakOpposingSightingsCannotOverrideProvenTransfer() {
    Brain brain;
    Sight provenWait;
    provenWait.v[CELLS] = 1;
    provenWait.setMotion(Cube, 0.f);
    provenWait.add(44.f, 0.f, 1);
    brain.remember(provenWait, false, true);

    // Many weak failed-run examples recommend the opposite action. They may
    // inform neural training, but must not outweigh a proven cross-level lesson.
    for (int value = 0; value < 40; ++value) {
        Sight weak = provenWait;
        int row = value % GRID_H;
        int col = 8 + (value / GRID_H) % 4;
        int kind = value % OBJECT_KINDS;
        weak.v[(row * GRID_W + col) * OBJECT_KINDS + kind] = 1;
        brain.remember(weak, true, false);
    }

    Sight shifted = provenWait;
    shifted.v[(3 * GRID_W + 2) * OBJECT_KINDS + 1] = 0;
    shifted.v[(3 * GRID_W + 3) * OBJECT_KINDS + 1] = 1;
    float decision = brain.think(shifted);
    assert(brain.recallKind() == 1);
    assert(brain.recallConfidence() > 0.30f);
    assert(decision < 0.5f);
}

static void testOptimizerStatePersistsAcrossSaveLoad() {
    Brain original;
    Sight state;
    state.v[CELLS] = 1;
    state.setMotion(Cube, 0.f);
    state.add(44.f, 0.f, 1);
    original.remember(state, true, true);

    // Make several real optimizer updates so both moment arrays and bias
    // correction powers contain non-default values.
    for (int i = 0; i < 7; ++i)
        original.think(state, i % 2, 0.75f);
    assert(original.optimizerUpdates() == 7);
    assert(original.adamM.size() == original.w.size());
    assert(original.adamV.size() == original.w.size());

    std::stringstream saved;
    original.write(saved);
    Brain restored;
    restored.read(saved);
    assert(restored.optimizerUpdates() == original.optimizerUpdates());
    assert(restored.adamM.size() == original.adamM.size());
    assert(restored.adamV.size() == original.adamV.size());
    assert(restored.beta1Power == original.beta1Power);
    assert(restored.beta2Power == original.beta2Power);
    for (size_t i = 0; i < original.w.size(); ++i) {
        assert(restored.w[i] == original.w[i]);
        assert(restored.adamM[i] == original.adamM[i]);
        assert(restored.adamV[i] == original.adamV[i]);
    }

    // Continuing from the same state should produce identical next-step
    // predictions and optimizer updates after a restart.
    float a = original.think(state, 1, 0.6f);
    float b = restored.think(state, 1, 0.6f);
    assert(a == b);
    assert(original.optimizerUpdates() == restored.optimizerUpdates());
    for (size_t i = 0; i < original.w.size(); ++i)
        assert(original.w[i] == restored.w[i]);
}

static void testFastExactAndFuzzySightReading() {
    Brain brain;
    Sight learned;
    learned.v[CELLS] = 1;
    learned.setMotion(Cube, 0.f);
    learned.add(44.f, 0.f, 1);
    brain.remember(learned, true, true); // proven by an improving route

    float exact = brain.think(learned);
    assert(exact > 0.98f);
    assert(brain.recallKind() == 2);
    assert(brain.recallConfidence() == 1.f);

    // A nearby layout has the same mode, grounding, nearest hazard and timing
    // band, but contains one extra distant object. It should transfer the proven
    // decision instead of treating the state as completely unseen.
    Sight nearby = learned;
    nearby.add(80.f, 30.f, 0);
    float transferred = brain.think(nearby);
    assert(brain.recallKind() == 1);
    assert(brain.recallConfidence() > 0.55f);
    assert(transferred > 0.5f);

    Sight otherMode = nearby;
    otherMode.setMotion(Ship, 0.f);
    brain.think(otherMode);
    assert(brain.recallKind() == 0);
}

static void testFailedRunMemoryIsNotTreatedAsProven() {
    Brain brain;
    Sight weak;
    weak.v[CELLS] = 1;
    weak.setMotion(Cube, 0.f);
    weak.add(44.f, 0.f, 1);
    brain.remember(weak, true, false);
    brain.think(weak);
    // Merely observing a state during a failed attempt is not enough to lock
    // the action as an exact replay decision.
    assert(brain.recallKind() != 2);
    assert(brain.confirmedSize() == 0);

    // A later improving run can confirm that same state.
    brain.remember(weak, true, true);
    assert(brain.confirmedSize() == 1);
    assert(brain.think(weak) > 0.98f);
}

static void testFailedRunObservationsDoNotTrainNetwork() {
    Brain brain;
    Sight luckyJump;
    luckyJump.v[CELLS] = 1;
    luckyJump.setMotion(Cube, 0.f);
    luckyJump.add(42.f, 0.f, 1);

    // One failed attempt that happened to survive after a press is only a note.
    brain.remember(luckyJump, true, false);
    assert(brain.trustedIndices[1].empty());
    brain.queueStudy(128);
    brain.studySlice(128);
    assert(brain.optimizerUpdates() == 0);

    // Once a genuinely improved route confirms the same decision, it becomes
    // eligible for training.
    brain.remember(luckyJump, true, true);
    assert(!brain.trustedIndices[1].empty());
    brain.queueStudy(32);
    brain.studySlice(32);
    assert(brain.optimizerUpdates() > 0);
}

static void testSafeRelearnDropsOldUnverifiedBrain() {
    Brain brain;
    Sight oldBadJump;
    oldBadJump.v[CELLS] = 1;
    oldBadJump.setMotion(Cube, 0.f);
    oldBadJump.add(52.f, 7.f, 9); // unlike the built-in spike teaching examples
    brain.remember(oldBadJump, true, true);
    brain.think(oldBadJump, 1);
    assert(brain.confirmed.contains(oldBadJump.v));
    assert(brain.optimizerUpdates() == 1);

    size_t before = brain.size();
    brain.resetForSafeRelearn();
    assert(brain.size() >= before);
    assert(!brain.confirmed.contains(oldBadJump.v));
    assert(brain.optimizerUpdates() == 0);
    assert(brain.trustedIndices[1].size() + brain.trustedIndices[0].size() > 0);
    assert(brain.pendingStudy() >= 12000);
}

static void testFailedSavedPathIsNotAutomaticallyProven() {
    Brain brain;
    Search search;
    search.best = {{100, 8, Cube}};
    search.bestStep = 500;
    search.begin(false);
    Sight state;
    state.v[CELLS] = 1;
    state.setMotion(Cube, 0.f);
    state.add(70.f, 0.f, 1);
    for (int step = 0; step <= 500; ++step) {
        search.down(step, brain, [state] { return state; }, false, false, false, Cube);
    }
    assert(!search.end(500, false, brain, 10.0f, 10.0f, 0));
    assert(brain.confirmedSize() == 0);
    brain.queueStudy(128);
    brain.studySlice(128);
    assert(brain.optimizerUpdates() == 0);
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
    a.best = {{100, 12, Wave}, {220, 24, Ship}};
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
    assert(b.best[0].mode == Wave && b.best[1].mode == Ship);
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
        if (attempt == 0) assert(search.releaseGapCount() >= 1);
        assert(search.lastCandidateMode() >= 0);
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

static void testRepeatedStuckCubeAttemptsTryRemovingNearbyJump() {
    Brain brain;
    Search search;
    search.best = {{450, 40, Cube}};
    search.bestStep = 500;
    search.setRandomSeed(91);

    // First baseline and two ordinary retries fail at the same obstacle.
    for (int attempt = 0; attempt < 3; ++attempt) {
        search.begin(false);
        search.end(500, false, brain, -1.f, -1.f, 0);
    }

    // The next retry must explicitly test the route without the nearby jump,
    // rather than only nudging the old jump by a few ticks.
    search.begin(false);
    assert(search.lastCandidateMode() == 3);
    assert(search.technique == std::string("testing the route without the repeated jump"));
    assert(search.best.empty());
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
    bool tinyPercentGain = search.end(160, false, brain, 84.16f, 84.10f, 0);
    assert(!tinyPercentGain);
    assert(search.stuck == 2);

    search.begin(false);
    bool realProgress = search.end(160, false, brain, 84.26f, 84.10f, 0);
    assert(realProgress);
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


static void testQueuedTrainingIsIncrementalAndPersistent() {
    Brain a;
    Sight positive;
    positive.v[CELLS] = 1;
    positive.setMotion(Cube, 0.f);
    positive.add(36.f, 0.f, 1);
    a.remember(positive, true, true);
    auto before = a.w;
    a.queueStudy(128);
    assert(a.pendingStudy() == 128);
    assert(a.studySlice(32) == 32);
    assert(a.pendingStudy() == 96);
    bool changed = false;
    for (size_t i = 0; i < a.w.size(); ++i)
        changed = changed || std::abs(a.w[i] - before[i]) > 1.0e-8f;
    assert(changed);

    std::stringstream save;
    a.write(save);
    Brain restored;
    restored.read(save);
    assert(restored.pendingStudy() == 96);
    assert(restored.size() == a.size());
    assert(restored.confirmedSize() == a.confirmedSize());
    restored.studySlice(200);
    assert(restored.pendingStudy() == 0);
}

static void testFullMemoryProtectsProvenLessons() {
    Brain brain;
    // Fill one action class with 5,000 distinct proven states. An unproven
    // observation must not evict any of those trusted decisions.
    Sight retained;
    for (int value = 0; value < 5000; ++value) {
        Sight state;
        state.v[CELLS] = 1;
        state.setMotion(Cube, 0.f);
        for (int bit = 0; bit < 13; ++bit)
            if ((value >> bit) & 1) state.v[bit] = 1;
        brain.lessons[1].push_back(state);
        brain.lessonStrength[1].push_back(4);
        if (value == 1) retained = state;
    }
    brain.known[retained.v] = true;
    brain.confirmed.insert(retained.v);
    assert(brain.size() == 5000);
    assert(brain.confirmedSize() == 1);

    Sight weak;
    weak.v[CELLS] = 1;
    weak.setMotion(Cube, 0.f);
    weak.v[13] = 1;
    brain.remember(weak, true, false);
    assert(brain.size() == 5000);
    assert(brain.confirmedSize() == 1);

    assert(brain.think(retained) > 0.98f);
    assert(brain.recallKind() == 2);
}

static void testSuccessfulTimingIsRefinedCoarseToFine() {
    Brain brain;
    Search search;
    search.best = {{100, 8, Cube}};
    search.bestStep = 500;
    search.setRandomSeed(41);

    // First failed baseline unlocks broad timing search.
    search.begin(false);
    search.end(500, false, brain, 10.0f, 10.0f, 0);
    search.begin(false);
    int firstCandidate = search.lastCandidateStart();
    assert(firstCandidate >= 0);
    assert(search.lastCandidateMode() != 5);
    for (int step = 0; step <= 536; ++step)
        search.down(step, brain, [] { return Sight{}; }, false, false, false, Cube);
    assert(search.end(536, false, brain, 10.2f, 10.0f, 0));

    // Verify the accepted route once. A repeated baseline death leaves the
    // optimizer free to refine the timing that produced the improvement.
    search.begin(false);
    for (int step = 0; step <= 536; ++step)
        search.down(step, brain, [] { return Sight{}; }, false, false, false, Cube);
    assert(!search.end(536, false, brain, 10.2f, 10.2f, 0));
    search.begin(false);
    assert(search.isRefiningTiming());
    assert(search.lastCandidateMode() == 7);
    assert(search.lastCandidateStart() == firstCandidate + 12);

    std::stringstream saved;
    search.write(saved);
    Search restored;
    assert(restored.read(saved));
    assert(restored.isRefiningTiming());
    assert(restored.refinementRemaining() == search.refinementRemaining());
}

static void testFuzzySightReadingCanBeDisabledWithoutBreakingExactMemory() {
    Brain brain;
    Sight learned;
    learned.v[CELLS] = 1;
    learned.setMotion(Cube, 0.f);
    learned.add(40.f, 0.f, 1);
    brain.remember(learned, true, true);

    Sight nearby = learned;
    nearby.add(80.f, 30.f, 0);
    brain.setFuzzyRecallEnabled(false);
    brain.think(nearby);
    assert(brain.recallKind() == 0);
    brain.think(learned);
    assert(brain.recallKind() == 2);
}


static void testFlightPlannerLooksBeyondTheNearestColumn() {
    Sight s;
    s.setMotion(Ship, 0.f);
    // The immediate centre lane is open, but the upper corridor is blocked
    // repeatedly farther ahead. A one-column greedy choice would stay level;
    // the six-column planner should begin descending before the corridor closes.
    for (int col = 1; col < 6; ++col) {
        float dx = static_cast<float>(col * 20);
        s.add(dx, 15.f, 1);
        s.add(dx, 45.f, 1);
        s.add(dx, 75.f, 1);
    }
    assert(s.flightHint() == -1);
}


static void testTargetLeadAdaptsToMovementMode() {
    Brain brain;
    auto estimate = [&](int mode) {
        Search search;
        search.begin(false);
        for (int step = 0; step <= 16; step += 4) {
            search.down(step, brain, [step, mode] {
                Sight s;
                s.setMotion(mode, 0.f);
                s.worldX = static_cast<float>(step) * 2.f;
                s.add(100.f - static_cast<float>(step) * 2.f, 0.f, 1);
                return s;
            }, true, true, false, mode);
        }
        return search.targetStep();
    };
    int cubeTarget = estimate(Cube);
    int waveTarget = estimate(Wave);
    assert(cubeTarget >= 0 && waveTarget >= 0);
    // Wave control is continuous and must start correcting its trajectory
    // earlier than a cube's tap-to-jump decision.
    assert(waveTarget < cubeTarget);
}


static void testUnprovenFuzzyMemoryCannotDriveSightReading() {
    Brain brain;
    Sight observed;
    observed.v[CELLS] = 1;
    observed.setMotion(Cube, 0.f);
    observed.add(40.f, 0.f, 1);
    brain.remember(observed, true, false);

    Sight nearby = observed;
    nearby.v[0] = 1; // a small layout difference, still a fuzzy match
    (void)brain.think(nearby);
    assert(brain.recallKind() != 1);
    assert(brain.recallConfidence() < 0.01f);
}

static void testPrioritizedReplayUpdatesAndPersists() {
    Brain brain;
    Sight hard;
    hard.v[CELLS] = 1;
    hard.setMotion(Cube, 0.f);
    hard.add(38.f, 0.f, 1);
    brain.remember(hard, true, true);
    assert(brain.lessonPriority[1].size() == 1);
    uint8_t before = brain.lessonPriority[1][0];
    brain.queueStudy(40);
    brain.studySlice(40); // one memory is sampled every time
    assert(brain.lessonPriority[1][0] != 0);

    std::stringstream save;
    brain.write(save);
    Brain restored;
    restored.read(save);
    assert(restored.lessonPriority[1].size() == 1);
    assert(restored.lessonPriority[1][0] == brain.lessonPriority[1][0]);
    assert(restored.lessonPriority[1][0] != before);
}

static void testDecisionCadenceTightensNearTargets() {
    assert(decisionCadence(Cube, -1) == 4);
    assert(decisionCadence(Cube, 70) == 2);
    assert(decisionCadence(Cube, 24) == 1);
    assert(decisionCadence(Wave, 100) == 2);
    assert(decisionCadence(Wave, 24) == 1);
    assert(decisionCadence(Ufo, 48) == 2);
    assert(decisionCadence(Ufo, 16) == 1);
}


static void testProvenMemoryCanReplaceAWellLearnedOldLesson() {
    Brain brain;
    Sight victim;
    for (int value = 0; value < 5000; ++value) {
        Sight state;
        state.v[CELLS] = 1;
        state.setMotion(Cube, 0.f);
        for (int bit = 0; bit < 13; ++bit)
            if ((value >> bit) & 1) state.v[bit] = 1;
        if (value == 0) victim = state;
        brain.lessons[1].push_back(state);
        brain.lessonStrength[1].push_back(4);
        brain.lessonPriority[1].push_back(value == 0 ? 10 : 200);
    }
    brain.known[victim.v] = true;
    brain.confirmed.insert(victim.v);

    Sight incoming;
    incoming.v[CELLS] = 1;
    incoming.setMotion(Cube, 0.f);
    incoming.v[20] = 1;
    brain.remember(incoming, true, true);

    assert(brain.size() == 5000);
    assert(!brain.known.contains(victim.v));
    assert(brain.known.contains(incoming.v));
    assert(brain.confirmed.contains(incoming.v));
}

static void testTraceComparisonDetectsStableReplayAndDrift() {
    std::vector<TraceSample> expected;
    std::vector<TraceSample> actual;
    for (int step = 0; step <= 40; step += 4) {
        TraceSample sample;
        sample.step = step;
        sample.x = static_cast<float>(step) * 2.f;
        sample.y = 120.f + std::sin(static_cast<float>(step) * 0.1f) * 4.f;
        sample.vy = 3.f;
        sample.mode = Cube;
        sample.grounded = step % 8 == 0;
        sample.inputDown = step >= 12 && step < 20;
        expected.push_back(sample);
        actual.push_back(sample);
    }
    auto stable = compareTraces(expected, actual);
    assert(stable.comparable && !stable.drift && !stable.earlyEnd);
    assert(stable.compared == static_cast<int>(expected.size()));

    actual[3].x += 12.f;
    auto displaced = compareTraces(expected, actual);
    assert(displaced.drift && !displaced.earlyEnd);
    assert(displaced.firstDrift == expected[3].step);

    actual.clear();
    for (int i = 0; i < 2; ++i) actual.push_back(expected[i]);
    auto early = compareTraces(expected, actual);
    assert(early.drift && early.earlyEnd);
    assert(early.firstDrift == actual.back().step + 4);
}

static void testUntrustworthyBaselineIsQuarantined() {
    Brain brain;
    Search search;
    search.best = {{20, 4, Cube}};
    search.bestStep = 100;
    search.begin(false);
    assert(search.isBaselineReplay());
    uint64_t acceptedPath = search.bestFingerprint();
    size_t memoryBefore = brain.size();

    // Even if percent/step looks better, an externally detected replay drift
    // must not replace the path, advance the stuck counter, or train memory.
    bool better = search.end(200, false, brain, 80.f, 20.f, 1000, false);
    assert(!better);
    assert(search.bestStep == 100);
    assert(search.bestFingerprint() == acceptedPath);
    assert(search.stuck == 0);
    assert(brain.size() == memoryBefore);
    assert(brain.pendingStudy() == 0);
    assert(std::string(search.doing).find("quarantined") != std::string::npos);
}

static void testHorizontalSpeedEstimatorRejectsPositionOutliers() {
    Brain brain;
    Search search;
    search.begin(false);
    for (int step = 0; step <= 64; step += 4) {
        search.down(step, brain, [step] {
            Sight sight;
            float x = static_cast<float>(step) * 2.f;
            if (step == 20) x += 500.f; // simulated checkpoint/camera discontinuity
            sight.worldX = x;
            sight.add(100.f, 0.f, 1);
            return sight;
        }, true, true, false);
    }
    // A naive moving average would retain the 500-unit discontinuity for many
    // attempts. The median/MAD estimator should return to the real 2 units/tick.
    assert(search.estimatedHorizontalSpeed() > 1.7f);
    assert(search.estimatedHorizontalSpeed() < 2.3f);
    assert(std::isfinite(search.horizontalSpeedUncertainty()));
}

static void testRepeatedBaselineDriftUnlocksControlledSearch() {
    Brain brain;
    Search search;
    search.best = {{20, 4, Cube}};
    search.bestStep = 100;

    search.begin(false);
    assert(search.isBaselineReplay());
    assert(!search.end(50, false, brain, 10.f, 10.f, 0, false));
    assert(search.baselineDriftStreak() == 1);
    assert(search.stuck == 0);

    // The drift counter survives quitting/reloading between attempts.
    std::stringstream save;
    search.write(save);
    Search restored;
    assert(restored.read(save));
    assert(restored.baselineDriftStreak() == 1);

    restored.begin(false);
    assert(restored.isBaselineReplay());
    assert(!restored.end(50, false, brain, 10.f, 10.f, 0, false));
    assert(restored.baselineDriftStreak() == 2);
    assert(restored.stuck == 1);

    // Two consecutive mismatches are enough to permit a controlled new
    // candidate. The original best route remains protected until it improves.
    restored.begin(false);
    assert(!restored.isBaselineReplay());
    assert(restored.experimentCount() > 0);
}

static void testSuccessfulBaselineResetsDriftStreak() {
    Brain brain;
    Search search;
    search.best = {{20, 4, Cube}};
    search.bestStep = 100;
    search.begin(false);
    search.end(50, false, brain, 10.f, 10.f, 0, false);
    assert(search.baselineDriftStreak() == 1);
    search.begin(false);
    assert(search.isBaselineReplay());
    search.end(100, false, brain, 10.f, 10.f, 0, true);
    assert(search.baselineDriftStreak() == 0);
}

static void testHorizontalSpeedEstimatorAdaptsToRealSpeedChange() {
    Brain brain;
    Search search;
    search.begin(false);
    for (int step = 0; step <= 64; step += 4) {
        search.down(step, brain, [step] {
            Sight sight;
            float x = step <= 20 ? static_cast<float>(step) * 2.f
                : 40.f + static_cast<float>(step - 20) * 10.f;
            sight.worldX = x;
            sight.add(100.f, 0.f, 1);
            return sight;
        }, true, true, false);
    }
    // Two consistent high-speed samples identify a real speed portal, while a
    // lone high sample remains an ignored outlier. The estimator must adapt.
    assert(search.estimatedHorizontalSpeed() > 8.f);
    assert(search.estimatedHorizontalSpeed() < 12.f);
}

static void testOptimizedSimilarityMatchesReference() {
    std::mt19937 rng(20270102u);
    for (int sample = 0; sample < 3000; ++sample) {
        Sight a, b;
        int modeA = static_cast<int>(rng() % MODE_COUNT);
        int modeB = sample % 5 == 0 ? (modeA + 1) % MODE_COUNT : modeA;
        a.setMotion(modeA, static_cast<float>(static_cast<int>(rng() % 41) - 20));
        b.setMotion(modeB, static_cast<float>(static_cast<int>(rng() % 41) - 20));
        a.v[CELLS] = static_cast<uint8_t>(rng() & 1u);
        b.v[CELLS] = static_cast<uint8_t>(rng() & 1u);
        a.v[CELLS + 2] = static_cast<uint8_t>((modeA == Ship || modeA == Ufo || modeA == Wave || modeA == Swing) ? 1 : 0);
        b.v[CELLS + 2] = static_cast<uint8_t>((modeB == Ship || modeB == Ufo || modeB == Wave || modeB == Swing) ? 1 : 0);
        for (int object = 0; object < 18; ++object) {
            int colA = static_cast<int>(rng() % GRID_W);
            int rowA = static_cast<int>(rng() % GRID_H);
            int colB = std::clamp(colA + static_cast<int>(rng() % 3) - 1, 0, GRID_W - 1);
            int rowB = std::clamp(rowA + static_cast<int>(rng() % 3) - 1, 0, GRID_H - 1);
            int kind = static_cast<int>(rng() % OBJECT_KINDS);
            a.v[(rowA * GRID_W + colA) * OBJECT_KINDS + kind] = 1;
            b.v[(rowB * GRID_W + colB) * OBJECT_KINDS + kind] = 1;
        }
        float reference = Brain::similarityReference(a, b);
        float optimized = Brain::similarity(a, b);
        assert(std::abs(reference - optimized) < 1.0e-6f);
    }
}

static void testFuzzyRecallCacheReusesStableSight() {
    Brain brain;
    Sight proven;
    proven.setMotion(Cube, 0.f);
    proven.v[CELLS] = 1;
    proven.add(64.f, 0.f, 1);
    brain.remember(proven, true, true);

    Sight nearby = proven;
    nearby.v.fill(0);
    nearby.setMotion(Cube, 0.f);
    nearby.v[CELLS] = 1;
    nearby.add(84.f, 0.f, 1);
    (void)brain.think(nearby);
    uint64_t before = brain.fuzzyCacheHits;
    (void)brain.think(nearby);
    assert(brain.fuzzyCacheHits == before + 1);
}

static void testMutationBanditOutperformsRoundRobinByAtLeastFiftyPercent() {
    static constexpr std::array<double, 5> successRates = {0.05, 0.07, 0.09, 0.11, 0.48};
    uint64_t banditSuccesses = 0;
    uint64_t roundRobinSuccesses = 0;
    constexpr int SEEDS = 32;
    constexpr int TRIALS = 1200;
    for (int seed = 1; seed <= SEEDS; ++seed) {
        std::mt19937 environment(static_cast<uint32_t>(seed * 917u));
        std::mt19937 selection(static_cast<uint32_t>(seed));
        std::array<std::array<uint8_t, 5>, TRIALS> outcomes{};
        for (int t = 0; t < TRIALS; ++t) {
            for (int arm = 0; arm < 5; ++arm) {
                std::bernoulli_distribution succeeds(successRates[arm]);
                outcomes[t][arm] = static_cast<uint8_t>(succeeds(environment));
            }
        }
        MutationBandit bandit;
        for (int t = 0; t < TRIALS; ++t) {
            int arm = bandit.choose(Cube, selection, 5);
            uint8_t reward = outcomes[t][arm];
            banditSuccesses += reward;
            bandit.observe(Cube, arm, reward ? 1.0 : 0.0);
            roundRobinSuccesses += outcomes[t][t % 5];
        }
    }
    // This is a controlled synthetic operator portfolio, not a claim about
    // real Geometry Dash completion rates. It proves the selector adapts when
    // one mutation family is substantially more productive than the others.
    assert(roundRobinSuccesses > 0);
    assert(banditSuccesses * 2 >= roundRobinSuccesses * 3);
}

static void testMutationBanditPersistence() {
    Search original;
    original.best = {{20, 4, Cube}};
    original.bestStep = 100;
    original.mutationBandit.observe(Cube, 4, 1.0);
    original.mutationBandit.observe(Cube, 4, 0.0);
    original.mutationBandit.observe(Ship, 5, 1.0);
    std::stringstream data;
    original.write(data);
    Search restored;
    assert(restored.read(data));
    assert(restored.mutationBandit.trials[Cube][4] == 2);
    assert(std::abs(restored.mutationBandit.averageReward(Cube, 4) - 0.5) < 1.0e-9);
    assert(restored.mutationBandit.trials[Ship][5] == 1);
}

static void testFullMemoryReplacementDoesNotDuplicateRecallSlot() {
    Brain brain;
    for (int n = 0; n < 5000; ++n) {
        Sight state;
        state.setMotion(Cube, 0.f);
        for (int bit = 0; bit < 13; ++bit)
            if ((n >> bit) & 1) state.v[bit] = 1;
        brain.remember(state, false, true);
    }
    assert(brain.lessons[0].size() == 5000);
    constexpr size_t victim = 17;
    brain.lessonPriority[0][victim] = 1;
    Sight replacement;
    replacement.setMotion(Cube, 0.f);
    replacement.v[CELLS] = 1;
    replacement.add(44.f, 0.f, 1);
    uint32_t key = Brain::memoryBucket(replacement);
    brain.remember(replacement, false, true);
    auto found = brain.bucketIndex[0].find(key);
    assert(found != brain.bucketIndex[0].end());
    int occurrences = 0;
    for (size_t index : found->second) if (index == victim) ++occurrences;
    assert(occurrences == 1);
}

static void testMutationBanditRespectsFeasibleOperatorMask() {
    MutationBandit bandit;
    std::mt19937 rng(44u);
    for (int arm = 0; arm < MutationBandit::ARMS; ++arm) {
        bandit.observe(Cube, arm, arm == 4 ? 1.0 : 0.0);
    }
    for (int i = 0; i < 100; ++i) {
        int selected = bandit.chooseMasked(Cube, rng,
            static_cast<uint8_t>((1u << 1) | (1u << 4)));
        assert(selected == 1 || selected == 4);
    }
    assert(bandit.chooseMasked(Cube, rng, 0) == -1);
}

int main() {
    testNearestTarget();
    testHazardDecisionTargetDoesNotCreepToCollision();
    testSavedPathKeepsNeutralWaitForOtherMode();
    testBestPathFingerprint();
    testCorruptReleaseWindowIsRejected();
    testBrainPersistence();
    testNearbySpatialShiftSightReading();
    testProvenMemorySurvivesBucketChurn();
    testWeakOpposingSightingsCannotOverrideProvenTransfer();
    testOptimizerStatePersistsAcrossSaveLoad();
    testFastExactAndFuzzySightReading();
    testFailedRunMemoryIsNotTreatedAsProven();
    testFailedRunObservationsDoNotTrainNetwork();
    testSafeRelearnDropsOldUnverifiedBrain();
    testFailedSavedPathIsNotAutomaticallyProven();
    testObjectTimingEstimate();
    testSearchPersistenceAndRandomState();
    testAdaptiveHoldHasReleaseWindows();
    testLegacySaveCompatibility();
    testSmallProgressIsKept();
    testEveryFailureChangesTheEffectiveTiming();
    testRepeatedStuckCubeAttemptsTryRemovingNearbyJump();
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
    testQueuedTrainingIsIncrementalAndPersistent();
    testFullMemoryProtectsProvenLessons();
    testSuccessfulTimingIsRefinedCoarseToFine();
    testFuzzySightReadingCanBeDisabledWithoutBreakingExactMemory();
    testFlightPlannerLooksBeyondTheNearestColumn();
    testTargetLeadAdaptsToMovementMode();
    testUnprovenFuzzyMemoryCannotDriveSightReading();
    testPrioritizedReplayUpdatesAndPersists();
    testDecisionCadenceTightensNearTargets();
    testProvenMemoryCanReplaceAWellLearnedOldLesson();
    testTraceComparisonDetectsStableReplayAndDrift();
    testUntrustworthyBaselineIsQuarantined();
    testHorizontalSpeedEstimatorRejectsPositionOutliers();
    testRepeatedBaselineDriftUnlocksControlledSearch();
    testSuccessfulBaselineResetsDriftStreak();
    testHorizontalSpeedEstimatorAdaptsToRealSpeedChange();
    testOptimizedSimilarityMatchesReference();
    testFuzzyRecallCacheReusesStableSight();
    testMutationBanditOutperformsRoundRobinByAtLeastFiftyPercent();
    testMutationBanditPersistence();
    testFullMemoryReplacementDoesNotDuplicateRecallSlot();
    testMutationBanditRespectsFeasibleOperatorMask();
    return 0;
}
