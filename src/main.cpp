// GD AI: learns a level by trial and error, entirely inside the game.
#include <Geode/Geode.hpp>
#include <Geode/modify/CCScheduler.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>
#include <Geode/modify/PauseLayer.hpp>
#include <Geode/modify/PlayLayer.hpp>
#include <Geode/utils/file.hpp>
#include <algorithm>
#include <cctype>
#include <random>
#include <sstream>
#include <string>

using namespace geode::prelude;

namespace ai {
    bool on = false, used = false, dead = false, won = false, restart = false, held = false;
    int speed = 1;
    std::string best, now;   // one '0' or '1' for every physics step
    std::string level;       // file name of the level that `best` belongs to
    int keep = 0;            // how many steps of `best` this attempt copies
    int attempts = 0, fails = 0;
    float bestPercent = 0.f;
    int decisionLeft = 0, pressChance = 5, longestHold = 8;
    bool wanted = false;
    std::mt19937 rng{std::random_device{}()};

    int between(int low, int high) {
        return std::uniform_int_distribution<int>(low, high)(rng);
    }

    std::string nameOf(PlayLayer* pl) {
        int id = pl->m_level->m_levelID.value();
        if (id > 0) return fmt::format("{}.txt", id);
        std::string name = "local_";
        for (char c : std::string(pl->m_level->m_levelName))
            name += std::isalnum(static_cast<unsigned char>(c)) ? c : '_';
        return name + ".txt";
    }

    void save() {
        std::ostringstream out;
        out << won << ' ' << bestPercent << ' ' << attempts << ' ' << best << '\n';
        auto result = geode::utils::file::writeString(Mod::get()->getSaveDir() / level, out.str());
        if (!result) log::warn("Could not save what the AI learned on this level");
    }

    void load(PlayLayer* pl) {
        level = nameOf(pl);
        best.clear(); won = false; bestPercent = 0.f; attempts = 0; fails = 0;
        auto result = geode::utils::file::readString(Mod::get()->getSaveDir() / level);
        if (!result) return;  // nothing saved for this level yet
        std::istringstream in(std::move(result).unwrap());
        in >> won >> bestPercent >> attempts >> best;
    }

    // Called at the start of every attempt
    void begin() {
        now.clear();
        dead = false;
        used = on;
        decisionLeft = 0;
        wanted = false;
        // Redo the end of the best run. The longer it is stuck, the further back it may go.
        int back = between(12, std::min(120 + fails * 3, 1500));
        keep = won ? static_cast<int>(best.size()) : std::max(0, static_cast<int>(best.size()) - back);
        // A different style each attempt: few or many presses, short or long holds
        static constexpr int chances[] = {3, 7, 14, 30};
        static constexpr int holds[] = {2, 6, 14, 30};
        pressChance = chances[between(0, 3)];
        longestHold = holds[between(0, 3)];
    }

    // Should the button be down on this physics step?
    bool decide() {
        size_t step = now.size();
        if (step < static_cast<size_t>(keep) && step < best.size()) return best[step] == '1';
        if (decisionLeft <= 0) {
            if (wanted) { wanted = false; decisionLeft = between(1, longestHold) * 3; }
            else if (between(1, 100) <= pressChance) { wanted = true; decisionLeft = between(1, longestHold) * 3; }
            else decisionLeft = 3;
        }
        --decisionLeft;
        return wanted;
    }

    void release(GJBaseGameLayer* game) {
        if (held) { game->handleButton(false, 1, true); held = false; }
    }

    void finished(float percent, bool completed) {
        ++attempts;
        if (completed || now.size() > best.size()) {
            best = now;
            bestPercent = completed ? 100.f : percent;
            won = completed;
            fails = 0;
            save();
        } else {
            if (won) won = false;  // the winning replay failed, so keep searching
            ++fails;
            if (attempts % 25 == 0) save();
        }
    }

    void label(PlayLayer* pl) {
        auto text = static_cast<CCLabelBMFont*>(pl->getChildByID("ai-text"_spr));
        if (!text) {
            text = CCLabelBMFont::create("", "bigFont.fnt");
            text->setID("ai-text"_spr);
            text->setAnchorPoint({0.f, 1.f});
            text->setScale(0.35f);
            text->setPosition({5.f, CCDirector::get()->getWinSize().height - 5.f});
            pl->addChild(text, 1000);
        }
        bool show = on && Mod::get()->getSettingValue<bool>("show-info");
        text->setVisible(show);
        if (show) text->setString(fmt::format("AI {}x  try {}  best {:.1f}%{}",
            speed, attempts + 1, bestPercent, won ? "  BEATEN" : "").c_str());
    }
}

class $modify(CCScheduler) {
    void update(float dt) {
        if (ai::on && PlayLayer::get()) dt *= ai::speed;
        CCScheduler::update(dt);
    }
};

class $modify(GJBaseGameLayer) {
    void update(float dt) {
        auto pl = PlayLayer::get();
        if (pl && static_cast<GJBaseGameLayer*>(pl) == this) {
            if (ai::restart) { ai::restart = false; pl->resetLevel(); }
            ai::label(pl);
        }
        GJBaseGameLayer::update(dt);
    }

    void processCommands(float dt, bool isHalfTick, bool isLastTick) {
        auto pl = PlayLayer::get();
        if (ai::on && pl && static_cast<GJBaseGameLayer*>(pl) == this && !isHalfTick
            && !ai::dead && !pl->m_player1->m_isDead) {
            bool down = ai::decide();
            if (down != ai::held) { this->handleButton(down, 1, true); ai::held = down; }
            ai::now += down ? '1' : '0';
        }
        GJBaseGameLayer::processCommands(dt, isHalfTick, isLastTick);
    }
};

class $modify(PlayLayer) {
    bool init(GJGameLevel* level, bool dontCreateObjects) {
        ai::on = false;  // always starts switched off in a new level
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
        if (ai::on && !ai::dead && object != m_anticheatSpike && player->m_isDead) {
            ai::dead = true;
            ai::finished(this->getCurrentPercent(), false);
        }
    }

    void levelComplete() {
        if (ai::on && !ai::dead) {
            ai::dead = true;
            ai::finished(100.f, true);
        }
        bool before = m_isTestMode;
        if (ai::used) m_isTestMode = true;
        PlayLayer::levelComplete();
        m_isTestMode = before;
    }

    void onQuit() {
        if (ai::on) ai::save();
        ai::on = false;
        PlayLayer::onQuit();
    }
};

class $modify(AIPauseLayer, PauseLayer) {
    void customSetup() {
        PauseLayer::customSetup();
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
        add(ai::on ? "AI: ON" : "AI: OFF", 80.f, menu_selector(AIPauseLayer::onAI));
        add(fmt::format("Speed {}x", ai::speed), 52.f, menu_selector(AIPauseLayer::onSpeed));
        add("Forget", 24.f, menu_selector(AIPauseLayer::onForget));
    }

    static void rename(CCObject* button, std::string const& text) {
        auto item = static_cast<CCMenuItemSpriteExtra*>(button);
        static_cast<ButtonSprite*>(item->getNormalImage())->setString(text.c_str());
    }

    void onAI(CCObject* button) {
        auto pl = PlayLayer::get();
        if (!pl) return;
        ai::on = !ai::on;
        if (ai::on) { ai::load(pl); ai::used = true; ai::restart = true; }
        else { ai::release(pl); ai::save(); }
        rename(button, ai::on ? "AI: ON" : "AI: OFF");
    }

    void onSpeed(CCObject* button) {
        ai::speed = ai::speed >= 8 ? 1 : ai::speed * 2;
        rename(button, fmt::format("Speed {}x", ai::speed));
    }

    void onForget(CCObject*) {
        auto pl = PlayLayer::get();
        if (!pl) return;
        ai::level = ai::nameOf(pl);
        ai::best.clear(); ai::won = false; ai::bestPercent = 0.f; ai::attempts = 0; ai::fails = 0;
        ai::save();
        ai::restart = ai::on;
        Notification::create("AI memory for this level cleared")->show();
    }
};
