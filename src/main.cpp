// GD AI 6.7.0: mode-aware flight control, per-mode learning, and a compact HUD. Search logic is in Search.hpp.
#include <Geode/Geode.hpp>
#include <Geode/modify/CCScheduler.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>
#include <Geode/modify/PauseLayer.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <Geode/ui/Popup.hpp>
#include <Geode/utils/file.hpp>
#include <algorithm>
#include <cctype>
#include <map>
#include <sstream>
#include <string>
#include "Search.hpp"

using namespace geode::prelude;

namespace ai {
    enum class Mode { Off, Learn, Watch };
    Mode mode = Mode::Off;
    bool used = false, over = false, restart = false, held = false;
    bool checkpointAssist = false, checkpointPlaced = false, checkpointAssistOwned = false;
    bool practiceModeBeforeAI = false;
    bool checkpointRestoreObserved = false;
    int speed = 1, step = 0, attempts = 0, checkpointStep = 0;
    float checkpointTargetPercent = 75.f, checkpointX = -1.f, lastPlayerX = -1.f;
    gdai::Brain brain;  // shared by every level
    bool brainLoaded = false;
    struct Thing { float x, y; int kind; };
    struct PositionSample { float x; int step; };
    std::vector<Thing> things;  // classified gameplay objects, sorted left to right
    std::vector<PositionSample> checkpointSamples; // maps a restored x-position back to AI ticks
    std::string sight = "nothing yet", lesson = "no crashes yet";
    float bestPercent = 0.f;
    int currentMode = gdai::Cube;
    gdai::Search search;
    std::map<int, float> places;  // where in the level a run that ended on a given step was
    std::string level;            // file that `search` belongs to

    bool on() { return mode != Mode::Off; }

    const char* objectName(int kind) {
        static constexpr char const* names[] = {
            "block", "hazard", "jump pad", "gravity pad", "jump ring",
            "special orb", "dash ring", "mode portal", "state portal", "trigger"
        };
        return kind >= 0 && kind < static_cast<int>(std::size(names))
            ? names[kind] : "none";
    }

    std::string targetInfo() {
        int kind = search.targetKind();
        int ticks = search.targetInTicks(step);
        if (kind < 0 || search.targetStep() < 0) return "none detected";
        if (ticks < 0) return fmt::format("{} passed", objectName(kind));
        return fmt::format("{} in {} ticks", objectName(kind), ticks);
    }

    std::string nameOf(PlayLayer* pl) {
        int id = pl->m_level->m_levelID.value();
        if (id > 0) return fmt::format("{}.v3.txt", id);
        std::string name = "local_";
        for (char c : std::string(pl->m_level->m_levelName))
            name += std::isalnum(static_cast<unsigned char>(c)) ? c : '_';
        return name + ".v3.txt";
    }

    void put(std::string const& name, std::string const& text) {
        if (!geode::utils::file::writeString(Mod::get()->getSaveDir() / name, text))
            log::warn("Could not save {}", name);
    }

    int modeOf(PlayerObject* p) {
        if (!p) return gdai::Cube;
        if (p->m_isShip) return gdai::Ship;
        if (p->m_isDart) return gdai::Wave;
        if (p->m_isSwing) return gdai::Swing;
        if (p->m_isBird) return gdai::Ufo;
        if (p->m_isBall) return gdai::Ball;
        if (p->m_isRobot) return gdai::Robot;
        if (p->m_isSpider) return gdai::Spider;
        return gdai::Cube;
    }

    const char* modeName(int mode) {
        static constexpr char const* names[] = {
            "CUBE", "SHIP", "BALL", "UFO", "WAVE", "ROBOT", "SPIDER", "SWING"
        };
        return mode >= 0 && mode < static_cast<int>(std::size(names)) ? names[mode] : "UNKNOWN";
    }

    // New mode/velocity features use brain7.txt. The old brain6.txt remains
    // untouched and is imported once, preserving its original object-grid and
    // six player-feature weights before the new mode channels are learned.
    void loadBrain() {
        if (brainLoaded) return;
        brainLoaded = true;
        auto dir = Mod::get()->getSaveDir();
        if (auto memory = geode::utils::file::readString(dir / "brain7.txt")) {
            std::istringstream in(std::move(memory).unwrap());
            brain.read(in);
            return;
        }
        if (auto legacy = geode::utils::file::readString(dir / "brain6.txt")) {
            std::istringstream in(std::move(legacy).unwrap());
            brain.readLegacy(in);
            log::info("Imported 6.6 learning memory into brain7.txt format");
            return;
        }
        brain.teachSpikes();
    }

    void save() {
        if (level.empty()) return;
        loadBrain();
        std::ostringstream out, memory;
        out << bestPercent << ' ' << attempts << '\n';
        search.write(out);
        put(level, out.str());
        brain.write(memory);
        put("brain7.txt", memory.str());
    }

    // GameObjectType describes the object's behavior, unlike its numeric object ID.
    // Keeping these classes separate lets the learner distinguish collision hazards,
    // touch pads, click rings, and mode-changing portals.
    int classifyObject(GameObjectType type) {
        switch (type) {
            case GameObjectType::Solid:
            case GameObjectType::Slope:
            case GameObjectType::Breakable:
            case GameObjectType::CollisionObject:
                return 0; // solid / collision geometry
            case GameObjectType::Hazard:
            case GameObjectType::AnimatedHazard:
                return 1; // lethal hazards
            case GameObjectType::YellowJumpPad:
            case GameObjectType::PinkJumpPad:
            case GameObjectType::RedJumpPad:
                return 2; // jump pads
            case GameObjectType::GravityPad:
            case GameObjectType::SpiderPad:
                return 3; // gravity / spider pads
            case GameObjectType::YellowJumpRing:
            case GameObjectType::PinkJumpRing:
            case GameObjectType::RedJumpRing:
                return 4; // jump rings
            case GameObjectType::GravityRing:
            case GameObjectType::GreenRing:
            case GameObjectType::DropRing:
            case GameObjectType::CustomRing:
            case GameObjectType::SpiderOrb:
            case GameObjectType::TeleportOrb:
                return 5; // special orbs
            case GameObjectType::DashRing:
            case GameObjectType::GravityDashRing:
                return 6; // hold-to-dash rings
            case GameObjectType::ShipPortal:
            case GameObjectType::CubePortal:
            case GameObjectType::BallPortal:
            case GameObjectType::UfoPortal:
            case GameObjectType::WavePortal:
            case GameObjectType::RobotPortal:
            case GameObjectType::SpiderPortal:
            case GameObjectType::SwingPortal:
                return 7; // movement-mode portals
            case GameObjectType::InverseGravityPortal:
            case GameObjectType::NormalGravityPortal:
            case GameObjectType::DualPortal:
            case GameObjectType::SoloPortal:
            case GameObjectType::RegularSizePortal:
            case GameObjectType::MiniSizePortal:
            case GameObjectType::InverseMirrorPortal:
            case GameObjectType::NormalMirrorPortal:
            case GameObjectType::GravityTogglePortal:
                return 8; // gravity, dual, size, and mirror portals
            case GameObjectType::TeleportPortal:
            case GameObjectType::Modifier:
            case GameObjectType::Special:
            case GameObjectType::EnterEffectObject:
                return 9; // teleporters and other trigger-like objects
            default:
                return -1; // decoration / collectibles without a useful movement cue
        }
    }

    void configureCheckpointAssist(PlayLayer* pl) {
        bool requested = Mod::get()->getSettingValue<bool>("checkpoint-assist");
        // The AI owns the Practice Mode choice for the duration of a run. When
        // assist is OFF it explicitly disables Practice Mode so deaths always
        // return to the start; when ON it enables Practice Mode for classic
        // levels. Platformer mode uses full-start learning to avoid mixing its
        // built-in checkpoint system with the classic checkpoint step counter.
        checkpointAssist = requested && pl && !pl->m_isPlatformer;
        search.setAnchor(0);
        checkpointPlaced = false;
        checkpointStep = 0;
        checkpointX = -1.f;
        lastPlayerX = -1.f;
        checkpointTargetPercent = bestPercent > 1.f
            ? std::max(0.f, bestPercent - 4.f)
            : 75.f;
        checkpointAssistOwned = false;
        checkpointRestoreObserved = false;
        checkpointSamples.clear();
        if (!pl) return;

        practiceModeBeforeAI = pl->m_isPracticeMode;
        bool desiredPracticeMode = checkpointAssist;
        if (pl->m_isPracticeMode != desiredPracticeMode) {
            pl->togglePracticeMode(desiredPracticeMode);
            checkpointAssistOwned = true;
        }
        if (checkpointAssist) pl->removeAllCheckpoints();
        search.setAnchor(0);
    }

    void restorePracticeMode(PlayLayer* pl) {
        if (pl && checkpointAssistOwned && pl->m_isPracticeMode != practiceModeBeforeAI)
            pl->togglePracticeMode(practiceModeBeforeAI);
        checkpointAssistOwned = false;
        checkpointAssist = false;
        checkpointPlaced = false;
        checkpointRestoreObserved = false;
        checkpointSamples.clear();
    }

    void maybePlaceCheckpoint(PlayLayer* pl) {
        if (mode != Mode::Learn || !checkpointAssist || checkpointPlaced || !pl || !pl->m_isPracticeMode
            || !pl->m_player1 || pl->m_player1->m_isDead) return;
        float percent = pl->getCurrentPercent();
        if (percent < checkpointTargetPercent || held) return;
        if (auto checkpoint = pl->markCheckpoint()) {
            checkpointPlaced = true;
            checkpointStep = step;
            checkpointX = pl->m_player1->getPositionX();
            checkpointSamples.push_back({checkpointX, checkpointStep});
            search.setAnchor(checkpointStep);
            lesson = fmt::format("practice checkpoint set at {:.1f}%", percent);
            save();
        }
    }

    bool resumeFromCheckpoint(float restoredX) {
        // Practice Mode may restore either the AI's checkpoint or a later
        // automatic checkpoint. Match its world position to the samples captured
        // during the attempt so the search resumes at the corresponding tick.
        int restoredStep = checkpointStep;
        float closest = 1.0e9f;
        for (auto const& sample : checkpointSamples) {
            float distance = std::abs(sample.x - restoredX);
            if (distance < closest) {
                closest = distance;
                restoredStep = sample.step;
            }
        }
        if (closest > 60.f || restoredStep + 240 < checkpointStep) return false;

        checkpointStep = restoredStep;
        checkpointX = restoredX;
        step = checkpointStep;
        over = false;
        held = false;
        lastPlayerX = checkpointX;
        checkpointRestoreObserved = false;
        checkpointSamples.clear();
        checkpointSamples.push_back({checkpointX, checkpointStep});
        search.setAnchor(checkpointStep);
        search.begin(false);
        lesson = fmt::format("resumed near {:.1f}% checkpoint", checkpointTargetPercent);
        return true;
    }

    void load(PlayLayer* pl) {
        level = nameOf(pl);
        search.clear();
        places.clear();
        bestPercent = 0.f;
        attempts = 0;
        auto dir = Mod::get()->getSaveDir();
        loadBrain();
        things.clear();
        for (auto object : CCArrayExt<GameObject*>(pl->m_objects)) {
            if (!object || object->m_objectType == GameObjectType::Decoration) continue;
            int kind = classifyObject(object->m_objectType);
            if (kind < 0) continue;
            things.push_back({object->getPositionX(), object->getPositionY(), kind});
        }
        std::sort(things.begin(), things.end(), [](auto& a, auto& b) { return a.x < b.x; });

        bool old = false;
        auto result = geode::utils::file::readString(dir / level);
        if (!result) {  // bring over progress from version 2.0
            result = geode::utils::file::readString(dir / (level.substr(0, level.size() - 7) + ".v2.txt"));
            old = true;
        }
        if (!result) return;
        std::istringstream in(std::move(result).unwrap());
        if (!(in >> bestPercent >> attempts)) return;
        if (old) search.readOld(in);
        else search.read(in);
    }

    // The AI sees object behavior classes and the player's local movement state.
    // Decoration and trigger effects are ignored because their outcome is not static.
    gdai::Sight sense(PlayerObject* p) {
        gdai::Sight view;
        int mode = modeOf(p);
        bool flying = mode == gdai::Ship || mode == gdai::Ufo || mode == gdai::Wave || mode == gdai::Swing;
        view.v[gdai::CELLS] = p->m_isOnGround;
        view.v[gdai::CELLS + 1] = p->m_isUpsideDown;
        view.v[gdai::CELLS + 2] = flying;
        view.v[gdai::CELLS + 3] = p->m_yVelocity > 1.f;
        view.v[gdai::CELLS + 4] = p->m_yVelocity < -1.f;
        view.v[gdai::CELLS + 5] = p->m_isBall || p->m_isSpider || p->m_isRobot;
        float x = p->getPositionX(), y = p->getPositionY();
        view.worldX = x;
        view.worldY = y;
        view.positionKnown = true;
        float up = p->m_isUpsideDown ? -1.f : 1.f;
        view.setMotion(mode, p->m_yVelocity * up);
        auto it = std::lower_bound(things.begin(), things.end(), x - 10.f,
            [](Thing const& t, float v) { return t.x < v; });
        sight = "clear ahead";
        bool first = true;
        static char const* names[] = {
            "block", "hazard", "jump pad", "gravity pad", "jump ring",
            "special orb", "dash ring", "mode portal", "state portal", "trigger"
        };
        for (; it != things.end() && it->x < x + 230.f; ++it) {
            if (std::abs(it->y - y) > 105.f) continue;
            view.add(it->x - x, (it->y - y) * up, it->kind);
            if (first) {
                sight = fmt::format("{} {:.0f} units ahead", names[it->kind],
                    std::max(0.f, it->x - x));
                first = false;
            }
        }
        return view;
    }

    // Called at the start of every attempt
    void begin() {
        auto pl = PlayLayer::get();
        step = 0;
        over = false;
        held = false;
        used = on();
        currentMode = pl && pl->m_player1 ? modeOf(pl->m_player1) : gdai::Cube;
        lastPlayerX = -1.f;
        checkpointRestoreObserved = false;
        checkpointSamples.clear();
        if (checkpointAssist && pl && pl->m_player1)
            checkpointSamples.push_back({pl->m_player1->getPositionX(), 0});
        if (!checkpointAssist) search.setAnchor(0);
        if (checkpointAssist) {
            checkpointPlaced = false;
            checkpointStep = 0;
            checkpointX = -1.f;
            if (pl) pl->removeAllCheckpoints();
            search.setAnchor(0);
        }
        if (on()) search.begin(mode == Mode::Watch);
    }

    void release(GJBaseGameLayer* game) {
        if (!game) return;
        // Send an explicit release whenever the AI owns input, even if its cached
        // flag desynchronised during a Practice Mode restore. Do not disturb
        // ordinary manual play while the AI is OFF.
        if (held || on()) game->handleButton(false, 1, true);
        held = false;
    }

    void finished(float percent, float x, bool completed) {
        auto pl = PlayLayer::get();
        if (over || !pl) return;
        over = true;
        ++attempts;
        bool wasBeaten = search.beaten;
        places[step] = x;
        bool better = search.end(step, completed, brain, percent, bestPercent);
        if (better) places[search.bestStep] = x;
        lesson = better ? "that path was better, keeping it"
            : fmt::format("ended at {:.1f}%, trying something else", percent);
        // Keep the accepted frontier stable until progress improves by at least
        // 0.05 percentage points; tiny per-attempt pixel changes accumulate
        // against the same target instead of moving the target every time.
        if (better || completed)
            bestPercent = std::max(bestPercent, completed ? 100.f : percent);
        if (completed && !wasBeaten && search.beaten)
            Notification::create("GD AI beat the level!", NotificationIcon::Success)->show();
        // Persist the tried-schedule fingerprints after every death so a restart
        // cannot accidentally repeat the same failed timing experiment.
        save();
    }

    // A red line in the level where the AI is currently stuck
    void marker(PlayLayer* pl) {
        auto line = pl->m_objectLayer->getChildByID("ai-marker"_spr);
        if (!line) {
            auto red = CCLayerColor::create({255, 60, 60, 120}, 3.f, 3000.f);
            red->setID("ai-marker"_spr);
            pl->m_objectLayer->addChild(red, 10000);
            line = red;
        }
        auto place = places.find(search.bestStep);
        bool show = on() && !search.beaten && place != places.end()
            && Mod::get()->getSettingValue<bool>("show-marker");
        line->setVisible(show);
        if (show) line->setPosition({place->second, 0.f});
    }

    void panel(PlayLayer* pl) {
        auto node = pl->getChildByID("ai-panel"_spr);
        if (!node) {
            node = CCNode::create();
            node->setID("ai-panel"_spr);
            node->setPosition({5.f, CCDirector::get()->getWinSize().height - 5.f});
            pl->addChild(node, 1000);

            auto text = CCLabelBMFont::create("", "bigFont.fnt");
            text->setID("text");
            text->setAnchorPoint({0.f, 1.f});
            text->setScale(0.3f);
            node->addChild(text);

            auto back = CCLayerColor::create({0, 0, 0, 150}, 150.f, 6.f);
            back->setPosition({0.f, -62.f});
            back->setID("back");
            node->addChild(back);

            auto fill = CCLayerColor::create({57, 231, 95, 255}, 0.f, 6.f);
            fill->setID("fill");
            fill->setPosition({0.f, -62.f});
            node->addChild(fill);
        }
        bool show = on() && Mod::get()->getSettingValue<bool>("show-info");
        node->setVisible(show);
        if (!show) return;

        auto label = static_cast<CCLabelBMFont*>(node->getChildByID("text"));
        bool compact = Mod::get()->getSettingValue<bool>("compact-hud");
        label->setScale(compact ? 0.24f : 0.3f);
        if (compact) {
            const char* state = held ? "HOLD" : "RELEASE";
            label->setString(fmt::format(
                "AI {}  BEST {:.1f}%  TRY {}  {}x\n{}  {}  {}\nEXP {}  STALL {}",
                mode == Mode::Learn ? "LEARN" : "WATCH", bestPercent, attempts + 1, speed,
                modeName(modeOf(pl->m_player1)), state, targetInfo(),
                search.experimentCount(), search.motionStallEvents()).c_str());
        } else {
            label->setString(fmt::format(
                "Best {:.1f}%   Attempt {}   speed {}x\nMode: {}   I see: {}\nTarget: {}\nI'm {}\nTechnique: {}\nMemory: wait {:.0f}%, press {:.0f}%\nExperiments: {}   duplicate skips: {}\nCandidate tick {} / {}   release gaps: {}\nMode changes: {}   stall recoveries: {}\nPractice checkpoint: {}\nLast: {}\n{} situations remembered",
                bestPercent, attempts + 1, speed, modeName(modeOf(pl->m_player1)), sight, targetInfo(),
                search.doing, search.technique, search.wait * 100, search.jump * 100,
                search.experimentCount(), search.duplicateCount(), search.lastCandidateStart(),
                search.lastCandidateLength(), search.releaseGapCount(), search.modeSwitchEvents(),
                search.motionStallEvents(),
                checkpointPlaced ? fmt::format("{:.1f}%", checkpointTargetPercent) : "off / not set",
                lesson, brain.size()).c_str());
        }
        // keep the bar under the text, however many lines it has
        float y = -node->getChildByID("text")->getScaledContentSize().height - 10.f;
        node->getChildByID("back")->setPositionY(y);
        node->getChildByID("fill")->setPositionY(y);
        node->getChildByID("fill")->setContentSize({1.5f * std::clamp(bestPercent, 0.f, 100.f), 6.f});
    }
}

class $modify(CCScheduler) {
    void update(float dt) {
        if (ai::on() && PlayLayer::get()) dt *= ai::speed;
        CCScheduler::update(dt);
    }
};

class $modify(GJBaseGameLayer) {
    void update(float dt) {
        auto pl = PlayLayer::get();
        if (pl && static_cast<GJBaseGameLayer*>(pl) == this) {
            if (ai::restart) { ai::restart = false; pl->resetLevel(); }
            ai::panel(pl);
            ai::marker(pl);
        }
        GJBaseGameLayer::update(dt);
    }

    void processCommands(float dt, bool isHalfTick, bool isLastTick) {
        auto pl = PlayLayer::get();
        if (ai::on() && pl && static_cast<GJBaseGameLayer*>(pl) == this && !isHalfTick
            && pl->m_player1 && !pl->m_player1->m_isDead) {
            float x = m_player1->getPositionX();
            // Practice mode restores the saved player state without restarting the
            // whole level. Detect that rewind and restart only the learned segment.
            if (ai::checkpointAssist && ai::checkpointPlaced && ai::over
                && ai::lastPlayerX > x + 24.f) {
                // Fallback if a particular game build restores the checkpoint
                // without passing through the reset/load hooks below.
                (void)ai::resumeFromCheckpoint(x);
            }
            if (!ai::over) {
                if (ai::checkpointAssist && ai::step % 4 == 0) {
                    ai::checkpointSamples.push_back({x, ai::step});
                    if (ai::checkpointSamples.size() > 40000)
                        ai::checkpointSamples.erase(ai::checkpointSamples.begin(), ai::checkpointSamples.begin() + 10000);
                }
                ai::maybePlaceCheckpoint(pl);
                ai::currentMode = ai::modeOf(m_player1);
                bool down = ai::search.down(
                    ai::step, ai::brain, [&] { return ai::sense(m_player1); },
                    Mod::get()->getSettingValue<bool>("object-aware-targets"),
                    Mod::get()->getSettingValue<bool>("adaptive-holds"),
                    Mod::get()->getSettingValue<bool>("anti-stall-recovery"),
                    ai::currentMode);
                if (down != ai::held) { this->handleButton(down, 1, true); ai::held = down; }
                ++ai::step;
            }
            ai::lastPlayerX = x;
        }
        GJBaseGameLayer::processCommands(dt, isHalfTick, isLastTick);
    }
};

class $modify(PlayLayer) {
    bool init(GJGameLevel* level, bool dontCreateObjects) {
        ai::mode = ai::Mode::Off;  // always starts switched off in a new level
        ai::currentMode = gdai::Cube;
        ai::level.clear();
        ai::used = false;
        ai::held = false;
        ai::checkpointAssist = false;
        ai::checkpointPlaced = false;
        ai::checkpointAssistOwned = false;
        ai::practiceModeBeforeAI = false;
        ai::checkpointRestoreObserved = false;
        ai::checkpointSamples.clear();
        ai::checkpointStep = 0;
        ai::checkpointX = -1.f;
        ai::lastPlayerX = -1.f;
        return PlayLayer::init(level, dontCreateObjects);
    }

    void loadFromCheckpoint(CheckpointObject* checkpoint) {
        PlayLayer::loadFromCheckpoint(checkpoint);
        if (ai::mode == ai::Mode::Learn && ai::checkpointAssist
            && ai::checkpointPlaced && m_isPracticeMode && checkpoint)
            ai::checkpointRestoreObserved = true;
    }

    void resetLevel() {
        // resetLevel clears the transient active checkpoint pointer before it
        // restores Practice Mode state. Observe loadFromCheckpoint instead, then
        // map the restored position back to the absolute AI tick counter.
        // WATCH must replay from the beginning, not inherit the learning
        // checkpoint. Clear it before the game's reset routine chooses a spawn.
        if (ai::mode == ai::Mode::Watch && ai::checkpointAssist) {
            removeAllCheckpoints();
            ai::checkpointPlaced = false;
            ai::checkpointSamples.clear();
        }
        bool checkpointExpected = ai::mode == ai::Mode::Learn && ai::checkpointAssist
            && ai::checkpointPlaced && m_isPracticeMode && !m_isPlatformer;
        float beforeX = m_player1 ? m_player1->getPositionX() : -1.f;
        ai::checkpointRestoreObserved = false;
        ai::release(this);
        PlayLayer::resetLevel();
        float afterX = m_player1 ? m_player1->getPositionX() : -1.f;
        bool checkpointRespawn = checkpointExpected && afterX >= ai::checkpointX - 40.f
            && (ai::checkpointRestoreObserved || beforeX > afterX + 24.f);
        if (!checkpointRespawn || !ai::resumeFromCheckpoint(afterX)) ai::begin();
    }

    // While the AI has touched an attempt, it counts as a test: no stars, no saved progress
    void destroyPlayer(PlayerObject* player, GameObject* object) {
        bool before = m_isTestMode;
        if (ai::used) m_isTestMode = true;
        PlayLayer::destroyPlayer(player, object);
        m_isTestMode = before;
        if (ai::on() && object != m_anticheatSpike && player->m_isDead) {
            ai::finished(this->getCurrentPercent(), m_player1->getPositionX(), false);
            // Release input on every death, including full-start mode. Otherwise
            // a held button can survive the death transition into the next run.
            ai::release(this);
        }
    }

    void levelComplete() {
        if (ai::on()) ai::finished(100.f, m_player1->getPositionX(), true);
        bool before = m_isTestMode;
        if (ai::used) m_isTestMode = true;
        PlayLayer::levelComplete();
        m_isTestMode = before;
    }

    void onQuit() {
        if (ai::on()) ai::save();
        ai::release(this);
        ai::mode = ai::Mode::Off;
        ai::restorePracticeMode(this);
        PlayLayer::onQuit();
    }
};

class $modify(AIPauseLayer, PauseLayer) {
    void customSetup() {
        PauseLayer::customSetup();
        if (ai::on()) ai::save();  // so quitting from here loses nothing
        auto menu = CCMenu::create();
        menu->setPosition({0.f, 0.f});
        this->addChild(menu, 100);
        auto add = [&](std::string const& text, float y, SEL_MenuHandler action) {
            auto sprite = ButtonSprite::create(text.c_str());
            sprite->setScale(0.55f);
            auto button = CCMenuItemSpriteExtra::create(sprite, this, action);
            button->setPosition({55.f, y});
            menu->addChild(button);
        };
        add(modeName(), 80.f, menu_selector(AIPauseLayer::onMode));
        add(fmt::format("Speed {}x", ai::speed), 52.f, menu_selector(AIPauseLayer::onSpeed));
        add("Forget", 24.f, menu_selector(AIPauseLayer::onForget));
    }

    static std::string modeName() {
        if (ai::mode == ai::Mode::Learn) return "AI: LEARN";
        return ai::mode == ai::Mode::Watch ? "AI: WATCH" : "AI: OFF";
    }

    static void rename(CCObject* button, std::string const& text) {
        auto item = static_cast<CCMenuItemSpriteExtra*>(button);
        static_cast<ButtonSprite*>(item->getNormalImage())->setString(text.c_str());
    }

    // OFF -> LEARN -> WATCH -> OFF
    void onMode(CCObject* button) {
        auto pl = PlayLayer::get();
        if (!pl) return;
        if (ai::mode == ai::Mode::Off) {
            ai::load(pl);
            ai::mode = ai::Mode::Learn;
            ai::used = true;
            ai::configureCheckpointAssist(pl);
            ai::restart = true;
        } else if (ai::mode == ai::Mode::Learn) {
            ai::save();
            ai::mode = ai::Mode::Watch;
            ai::restart = true;
        } else {
            ai::release(pl);
            ai::mode = ai::Mode::Off;
            ai::restorePracticeMode(pl);
        }
        rename(button, modeName());
    }

    void onSpeed(CCObject* button) {
        ai::speed = ai::speed >= 16 ? 1 : ai::speed * 2;
        rename(button, fmt::format("Speed {}x", ai::speed));
    }

    void onForget(CCObject*) {
        geode::createQuickPopup("Forget level", "Clear this level's path? Shared memory is kept.",
            "Cancel", "Forget", [](FLAlertLayer*, bool yes) {
                auto pl = PlayLayer::get();
                if (!yes || !pl) return;
                ai::level = ai::nameOf(pl);
                ai::search.clear();
                ai::places.clear();
                ai::bestPercent = 0.f;
                ai::attempts = 0;
                ai::save();
                ai::restart = ai::on();
            });
    }
};
