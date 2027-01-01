// GD AI: learns a level inside the game. The learning itself is in Search.hpp.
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
    int speed = 1, step = 0, attempts = 0;
    gdai::Brain brain;  // shared by every level
    bool brainLoaded = false;
    struct Thing { float x, y; int type; };
    std::vector<Thing> things;  // this level's objects, sorted left to right
    std::string sight = "nothing yet", lesson = "no crashes yet";
    float bestPercent = 0.f;
    gdai::Search search;
    std::map<int, float> places;  // where in the level a run that ended on a given step was
    std::string level;            // file that `search` belongs to

    bool on() { return mode != Mode::Off; }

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

    // must happen before any save, or an unread memory file would be overwritten
    void loadBrain() {
        if (brainLoaded) return;
        brainLoaded = true;
        if (auto memory = geode::utils::file::readString(Mod::get()->getSaveDir() / "brain.txt")) {
            std::istringstream in(std::move(memory).unwrap());
            brain.read(in);
        }
    }

    void save() {
        if (level.empty()) return;
        loadBrain();
        std::ostringstream out, memory;
        out << bestPercent << ' ' << attempts << '\n';
        search.write(out);
        put(level, out.str());
        brain.write(memory);
        put("brain.txt", memory.str());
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
            if (object->m_objectType == GameObjectType::Decoration) continue;
            things.push_back({object->getPositionX(), object->getPositionY(),
                static_cast<int>(object->m_objectType)});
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

    // Describes the moment: the player's state and the two nearest objects ahead
    gdai::Key sense(PlayerObject* p) {
        uint64_t key = 1469598103934665603ull;
        auto add = [&](int v) { key = (key ^ static_cast<uint64_t>(v + 1000)) * 1099511628211ull; };
        add(p->m_isShip); add(p->m_isBall); add(p->m_isBird); add(p->m_isDart);
        add(p->m_isRobot); add(p->m_isSpider); add(p->m_isSwing);
        add(p->m_isUpsideDown); add(p->m_isOnGround);
        add(std::clamp(static_cast<int>(p->m_yVelocity / 4), -3, 3));
        add(static_cast<int>(p->m_playerSpeed * 10));
        uint64_t rough = 88172645463325252ull;
        auto addRough = [&](int v) { rough = (rough ^ static_cast<uint64_t>(v + 1000)) * 1099511628211ull; };
        addRough(p->m_isShip + 2 * p->m_isBall + 4 * p->m_isBird + 8 * p->m_isDart
            + 16 * p->m_isRobot + 32 * p->m_isSpider + 64 * p->m_isSwing);
        addRough(p->m_isUpsideDown); addRough(p->m_isOnGround);
        float x = p->getPositionX(), y = p->getPositionY();
        auto it = std::lower_bound(things.begin(), things.end(), x - 15.f,
            [](Thing const& t, float v) { return t.x < v; });
        int found = 0;
        sight = "clear ahead";
        for (; it != things.end() && it->x < x + 300.f && found < 2; ++it) {
            if (std::abs(it->y - y) > 120.f) continue;
            add(static_cast<int>((it->x - x) / 20.f));
            add(static_cast<int>((it->y - y) / 30.f));
            add(it->type);
            if (found++ == 0) {
                addRough(it->type);
                addRough(static_cast<int>((it->x - x) / 30.f));
                std::string what = it->type == 0 ? "block" : it->type == 2 ? "hazard"
                    : fmt::format("object type {}", it->type);
                sight = fmt::format("{} {:.0f} blocks ahead", what, std::max(0.f, it->x - x) / 30.f);
            }
        }
        return {key, rough};
    }

    // Called at the start of every attempt
    void begin() {
        step = 0;
        over = false;
        used = on();
        if (on()) search.begin(mode == Mode::Watch);
    }

    void release(GJBaseGameLayer* game) {
        if (held) { game->handleButton(false, 1, true); held = false; }
    }

    void finished(float percent, float x, bool completed) {
        if (over) return;
        over = true;
        ++attempts;
        bool wasBeaten = search.beaten;
        places[step] = x;
        bool better = search.end(step, completed, brain);
        lesson = better ? "that path was better, keeping it"
            : fmt::format("ended at {:.1f}%, trying something else", percent);
        bestPercent = std::max(bestPercent, completed ? 100.f : percent);
        if (completed && !wasBeaten && search.beaten)
            Notification::create("GD AI beat the level!", NotificationIcon::Success)->show();
        if (better || completed || attempts % 10 == 0) save();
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

        static_cast<CCLabelBMFont*>(node->getChildByID("text"))->setString(fmt::format(
            "Best {:.1f}%   Attempt {}   speed {}x\nI see: {}\nI'm {}\nTechnique: {}\nMemory: wait {:.0f}% safe, jump {:.0f}% safe\nLast: {}\n{} situations remembered",
            bestPercent, attempts + 1, speed, sight, search.doing, search.technique,
            search.wait * 100, search.jump * 100, lesson, brain.table.size()).c_str());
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
            && !ai::over && !pl->m_player1->m_isDead) {
            bool down = ai::search.down(ai::step, ai::brain, [&] { return ai::sense(m_player1); });
            if (down != ai::held) { this->handleButton(down, 1, true); ai::held = down; }
            ++ai::step;
        }
        GJBaseGameLayer::processCommands(dt, isHalfTick, isLastTick);
    }
};

class $modify(PlayLayer) {
    bool init(GJGameLevel* level, bool dontCreateObjects) {
        ai::mode = ai::Mode::Off;  // always starts switched off in a new level
        ai::level.clear();
        ai::used = false;
        ai::held = false;
        return PlayLayer::init(level, dontCreateObjects);
    }

    void resetLevel() {
        ai::release(this);
        PlayLayer::resetLevel();
        ai::begin();
    }

    // While the AI has touched an attempt, it counts as a test: no stars, no saved progress
    void destroyPlayer(PlayerObject* player, GameObject* object) {
        bool before = m_isTestMode;
        if (ai::used) m_isTestMode = true;
        PlayLayer::destroyPlayer(player, object);
        m_isTestMode = before;
        if (ai::on() && object != m_anticheatSpike && player->m_isDead)
            ai::finished(this->getCurrentPercent(), m_player1->getPositionX(), false);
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
        ai::mode = ai::Mode::Off;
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
            ai::restart = true;
        } else if (ai::mode == ai::Mode::Learn) {
            ai::save();
            ai::mode = ai::Mode::Watch;
            ai::restart = true;
        } else {
            ai::release(pl);
            ai::mode = ai::Mode::Off;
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
