#pragma once

#include "game.h"
#include "solver.h"
#include "trainer.h"
#include "raylib.h"
#include <string>
#include <vector>

struct HudState {
    bool active = false;
    bool show_path = false;
    int wins = 0;
    int played = 0;
    int last_steps = 0;
    double last_secs = 0.0;
    double rate = 0.0;

    std::vector<float> fill_hist;
    std::vector<float> step_hist;
    int last_apple_step = 0;

    bool editing_n = false;
    std::string n_text;

    SolverMove last_move{};

    void clear_run() {
        fill_hist.clear();
        step_hist.clear();
        last_apple_step = 0;
    }

    void on_apple(const Game& g) {
        int delta = g.steps() - last_apple_step;
        last_apple_step = g.steps();
        if (delta > 0) {
            step_hist.push_back(float(delta));
            if (step_hist.size() > 48) step_hist.erase(step_hist.begin());
        }
        fill_hist.push_back(100.0f * float(g.body().size()) / float(g.cells()));
        if (fill_hist.size() > 160) {
            std::vector<float> tmp;
            tmp.reserve(80);
            for (size_t i = 0; i < fill_hist.size(); i += 2) tmp.push_back(fill_hist[i]);
            fill_hist = std::move(tmp);
        }
    }
};

class View {
public:
    static constexpr int pad = 18;
    static constexpr int top_h = 44;
    static constexpr int panel_w = 328;
    static constexpr int board_px = 520;
    static constexpr int left_w = board_px + pad * 2;
    static constexpr int win_w = left_w + panel_w;
    static constexpr int win_h = top_h + board_px + pad * 2;

    View();
    ~View() = default;
    void close();

    Rectangle size_box() const;
    int clicked_button() const;

    void tick(float dt);
    void render(const Game& g, const Stats& st, float eps, int spd,
                bool fast_train, const HudState& hud, const char* msg);

private:
    float cell_px(const Game& g) const;
    Vector2 center(const Game& g, Pos p) const;
    void cache_board(const Game& g);
    void draw_board(const Game& g);
    void draw_path(const Game& g, const std::vector<Pos>& path) const;
    void draw_food(const Game& g, Pos p) const;
    void draw_snake(const Game& g) const;
    void draw_top(const Game& g, int score, int best, const HudState& hud, bool watching) const;
    void draw_solver_panel(const Game& g, const HudState& hud, int spd, const char* msg) const;
    void draw_net_panel(const Game& g, const Stats& st, float eps, int spd,
                        bool fast_train, const char* msg) const;
    void draw_line_plot(Rectangle box, const char* title, const std::vector<float>& vals,
                        float max_fixed, const char* suffix) const;
    void draw_bar_plot(Rectangle box, const char* title, const std::vector<float>& vals) const;
    void draw_btn(Rectangle r, const char* label, bool on = false) const;
    Rectangle btn_rect(int idx) const;

    Font mono_{};
    Font mono_bold_{};
    bool has_fonts_ = false;

    RenderTexture2D board_tex_{};
    int cached_n_ = -1;
    float time_ = 0.0f;
};
