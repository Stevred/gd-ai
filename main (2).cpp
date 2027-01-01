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
#include <vector>

using namespace geode::prelude;

namespace ai {
    bool on = false, used = false, dead = false, won = false, restart = false, held = false;
    int speed = 1;
    std::string best, now;   // one '0' or '1' for every physics step
    std::string plan;        // what this attempt copies: the best run, sometimes minus one jump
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

    // Where each press in a run starts
    std::vector<size_t> presses(std::string const& run) {
        std::vector<size_t> starts;
        for (size_t i = 0; i < run.size(); ++i)
            if (run[i] == '1' && (i == 0 || run[i - 1] == '0')) starts.push_back(i);
        return starts;
    }

    // Called at the start of every attempt
    void begin() {
        now.clear();
        plan = best;
        dead = false;
        used = on;
        decisionLeft = 0;
        wanted = false;
        // Redo the end of the best run. The longer it is stuck, the further back it may go.
        int back = between(12, std::min(120 + fails * 3, 1500));
        keep = won ? static_cast<int>(best.size()) : std::max(0, static_cast<int>(best.size()) - back);
        // Now and then, leave one jump out of the whole run to find out if it was needed
        auto starts = presses(best);
        if (!won && !starts.empty() && between(1, 6) == 1) {
            for (size_t i = starts[between(0, static_cast<int>(starts.size()) - 1)];
                 i < plan.size() && plan[i] == '1'; ++i)
                plan[i] = '0';
            keep = static_cast<int>(plan.size());
        }
        // A different style each attempt: few or many presses, short or long holds
        static constexpr int chances[] = {20, 50, 90, 150};
        pressChance = chances[between(0, 3)];
        longestHold = between(0, 3);
    }

    // Should the button be down on this physics step? `flying` means ship, wave or swing.
    bool decide(bool flying) {
        size_t step = now.size();
        if (step < static_cast<size_t>(keep) && step < plan.size()) return plan[step] == '1';
        if (decisionLeft <= 0) {
            static constexpr int tapHolds[] = {2, 4, 8, 16};
            static constexpr int flyHolds[] = {4, 8, 16, 30};
            int hold = between(1, flying ? flyHolds[longestHold] : tapHolds[longestHold]) * 3;
            if (wanted) { wanted = false; decisionLeft = flying ? hold : 6; }
            else if (between(1, 1000) <= (flying ? pressChance * 4 : pressChance)) {
                wanted = true;
                decisionLeft = hold;
            }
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
            // Got just as far with fewer presses: keep the tidier run
            if (now.size() == best.size() && presses(now).size() < presses(best).size()) {
                best = now;
                save();
            }
            if (won) won = false;  // the winning replay failed, so keep searching
            ++fails;
            if (attempts % 25 == 0) save();
        }
    }

    void label(PlayLayer* pl) {
        auto panel = pl->getChildByID("ai-panel"_spr);
        if (!panel) {
            panel = CCNode::create();
            panel->setID("ai-panel"_spr);
            panel->setPosition({5.f, CCDirector::get()->getWinSize().height - 5.f});
            pl->addChild(panel, 1000);

            auto text = CCLabelBMFont::create("", "bigFont.fnt");
            text->setID("text");
            text->setAnchorPoint({0.f, 1.f});
            text->setScale(0.35f);
            panel->addChild(text);

            auto back = CCLayerColor::create({0, 0, 0, 150}, 150.f, 7.f);
            back->setPosition({0.f, -36.f});
            panel->addChild(back);

            auto fill = CCLayerColor::create({57, 231, 95, 255}, 0.f, 7.f);
            fill->setID("fill");
            fill->setPosition({0.f, -36.f});
            panel->addChild(fill);
        }
        bool show = on && Mod::get()->getSettingValue<bool>("show-info");
        panel->setVisible(show);
        if (!show) return;
        static_cast<CCLabelBMFont*>(panel->getChildByID("text"))->setString(fmt::format(
            "Learned {:.1f}% of this level{}\nTry {}   stuck for {}   jumps {}   speed {}x",
            bestPercent, won ? " - BEATEN" : "", attempts + 1, fails, presses(best).size(), speed).c_str());
        panel->getChildByID("fill")->setContentSize({1.5f * std::clamp(bestPercent, 0.f, 100.f), 7.f});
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
            auto player = pl->m_player1;
            bool down = ai::decide(player->m_isShip || player->m_isDart || player->m_isSwing);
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
