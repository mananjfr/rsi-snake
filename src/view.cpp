#include "view.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {
constexpr Color col_mat      = {236, 234, 230, 255};
constexpr Color col_tile_a   = {199, 196, 190, 255};
constexpr Color col_tile_b   = {189, 186, 179, 255};
constexpr Color col_grid     = {156, 152, 144, 255};
constexpr Color col_box      = {226, 223, 218, 255};
constexpr Color col_input    = {248, 246, 242, 255};
constexpr Color col_div      = {184, 180, 173, 255};
constexpr Color col_ref      = {206, 203, 197, 255};

constexpr Color col_ink      = {35, 34, 31, 255};
constexpr Color col_ink_edge = {18, 17, 15, 255};
constexpr Color col_ink_mid  = {96, 93, 88, 255};
constexpr Color col_ink_dim  = {142, 138, 131, 255};

constexpr Color col_snake    = {78, 76, 72, 255};
constexpr Color col_head     = {210, 207, 201, 255};
constexpr Color col_apple    = {42, 39, 35, 255};
constexpr Color col_apple_hi = {92, 88, 82, 140};
constexpr Color col_shadow   = {35, 34, 31, 40};
constexpr Color col_path     = {35, 34, 31, 48};

constexpr Color col_btn_on   = {76, 74, 69, 255};
constexpr Color col_btn_hov  = {62, 60, 56, 255};
}

View::View() {
    const char* reg  = "/usr/share/fonts/truetype/hack/Hack-Regular.ttf";
    const char* bold = "/usr/share/fonts/truetype/hack/Hack-Bold.ttf";
    if (FileExists(reg) && FileExists(bold)) {
        mono_ = LoadFontEx(reg, 24, nullptr, 0);
        mono_bold_ = LoadFontEx(bold, 28, nullptr, 0);
        SetTextureFilter(mono_.texture, TEXTURE_FILTER_BILINEAR);
        SetTextureFilter(mono_bold_.texture, TEXTURE_FILTER_BILINEAR);
        has_fonts_ = true;
    } else {
        mono_ = GetFontDefault();
        mono_bold_ = GetFontDefault();
    }
    board_tex_ = LoadRenderTexture(board_px, board_px);
}

void View::close() {
    if (board_tex_.id != 0) {
        UnloadRenderTexture(board_tex_);
        board_tex_.id = 0;
    }
    if (has_fonts_) {
        UnloadFont(mono_);
        UnloadFont(mono_bold_);
        has_fonts_ = false;
    }
}

Rectangle View::size_box() const {
    return Rectangle{float(left_w + 16), float(top_h + 30), float(panel_w - 32), 30.0f};
}

Rectangle View::btn_rect(int idx) const {
    float px = float(left_w + 16);
    float total_w = float(panel_w - 32);
    float gap = 8.0f;
    float bw = (total_w - gap) * 0.5f;
    float bh = 28.0f;
    float y0 = float(win_h - 122);

    if (idx == 0) return {px, y0, bw, bh};
    if (idx == 1) return {px + bw + gap, y0, bw, bh};
    if (idx == 2) return {px, y0 + bh + 6.0f, bw, bh};
    if (idx == 3) return {px + bw + gap, y0 + bh + 6.0f, bw, bh};
    return {px, y0 + (bh + 6.0f) * 2.0f, total_w, bh};
}

int View::clicked_button() const {
    if (!IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) return 0;
    Vector2 mp = GetMousePosition();
    for (int i = 0; i < 5; ++i) {
        if (CheckCollisionPointRec(mp, btn_rect(i))) return i + 1;
    }
    return 0;
}

float View::cell_px(const Game& g) const {
    return float(board_px) / float(g.size());
}

Vector2 View::center(const Game& g, Pos p) const {
    float cs = cell_px(g);
    return {float(pad) + (float(p.x) + 0.5f) * cs, float(top_h + pad) + (float(p.y) + 0.5f) * cs};
}

void View::tick(float dt) {
    time_ += dt;
}

void View::cache_board(const Game& g) {
    int n = g.size();
    if (cached_n_ == n) return;
    cached_n_ = n;

    BeginTextureMode(board_tex_);
    ClearBackground(col_tile_a);
    float cs = float(board_px) / float(n);
    if (n <= 100) {
        for (int y = 0; y < n; ++y) {
            for (int x = 0; x < n; ++x) {
                if ((x + y) % 2 == 1) {
                    DrawRectangleRec({float(x) * cs, float(y) * cs, cs + 0.35f, cs + 0.35f}, col_tile_b);
                }
            }
        }
    }
    if (n <= 50) {
        for (int i = 1; i < n; ++i) {
            float p = float(i) * cs;
            DrawLineV({p, 0.0f}, {p, float(board_px)}, col_grid);
            DrawLineV({0.0f, p}, {float(board_px), p}, col_grid);
        }
    }
    EndTextureMode();
}

void View::draw_board(const Game& g) {
    cache_board(g);
    Rectangle r{float(pad), float(top_h + pad), float(board_px), float(board_px)};
    DrawTextureRec(board_tex_.texture, {0.0f, 0.0f, float(board_px), -float(board_px)}, {r.x, r.y}, WHITE);
    DrawRectangleLinesEx({r.x - 3, r.y - 3, r.width + 6, r.height + 6}, 3.0f, col_ink);
}

void View::draw_path(const Game& g, const std::vector<Pos>& path) const {
    if (path.empty() || g.body().empty() || g.size() > 40) return;
    float cs = cell_px(g);
    Vector2 prev = center(g, g.body().front());
    for (const Pos& p : path) {
        Vector2 cur = center(g, p);
        if (std::abs(cur.x - prev.x) + std::abs(cur.y - prev.y) <= cs * 1.3f) {
            DrawLineEx(prev, cur, 1.5f, col_path);
        }
        prev = cur;
    }
}

void View::draw_food(const Game& g, Pos p) const {
    float cs = cell_px(g);
    Vector2 c = center(g, p);
    if (cs < 8.0f) {
        DrawCircleV(c, std::max(2.6f, cs * 0.65f), col_apple);
        return;
    }
    float r = cs * 0.25f;
    DrawEllipse(static_cast<int>(c.x), static_cast<int>(c.y + r * 1.05f), r * 0.65f, r * 0.22f, col_shadow);
    DrawCircleV({c.x, c.y + r * 0.34f}, r * 0.54f, col_apple);
    DrawCircleV({c.x - r * 0.30f, c.y - r * 0.08f}, r * 0.60f, col_apple);
    DrawCircleV({c.x + r * 0.30f, c.y - r * 0.08f}, r * 0.60f, col_apple);
    DrawCircleV({c.x - r * 0.32f, c.y - r * 0.28f}, r * 0.16f, col_apple_hi);
    DrawLineEx({c.x, c.y - r * 0.50f}, {c.x + r * 0.16f, c.y - r * 1.05f}, std::max(1.5f, r * 0.19f), col_ink);
}

void View::draw_snake(const Game& g) const {
    const auto& s = g.body();
    if (s.empty()) return;

    int n = g.size();
    float cs = cell_px(g);
    float bx = float(pad);
    float by = float(top_h + pad);

    if (n > 40) {
        float outer = std::max(1.0f, cs * 0.96f);
        float inner = std::max(1.0f, cs * 0.72f);
        float o_off = (cs - outer) * 0.5f;
        float i_off = (cs - inner) * 0.5f;
        size_t len = s.size();

        for (size_t i = len; i-- > 0;) {
            DrawRectangleRec({bx + float(s[i].x) * cs + o_off, by + float(s[i].y) * cs + o_off, outer, outer}, col_ink);
        }
        for (size_t i = len; i-- > 0;) {
            float x = bx + float(s[i].x) * cs;
            float y = by + float(s[i].y) * cs;
            DrawRectangleRec({x + i_off, y + i_off, inner, inner}, (i == 0) ? col_head : col_snake);
            if (i > 0 && i + 1 < len) {
                int dx = s[i + 1].x - s[i].x;
                int dy = s[i + 1].y - s[i].y;
                if (dx == 1)       DrawRectangleRec({x + i_off + inner, y + i_off, cs - inner + 0.3f, inner}, col_snake);
                else if (dx == -1) DrawRectangleRec({x + i_off - (cs - inner), y + i_off, cs - inner + 0.3f, inner}, col_snake);
                else if (dy == 1)  DrawRectangleRec({x + i_off, y + i_off + inner, inner, cs - inner + 0.3f}, col_snake);
                else if (dy == -1) DrawRectangleRec({x + i_off, y + i_off - (cs - inner), inner, cs - inner + 0.3f}, col_snake);
            }
        }
        return;
    }

    float out_r = cs * 0.495f;
    float out_w = out_r * 2.0f;
    float in_r = cs * 0.405f;
    float in_w = in_r * 2.0f;
    size_t len = s.size();
    size_t start = (len >= 2) ? 1 : 0;

    for (size_t i = len; i-- > start;) {
        Vector2 c = center(g, s[i]);
        DrawCircleV(c, out_r, col_ink);
        if (i + 1 < len) DrawLineEx(c, center(g, s[i + 1]), out_w, col_ink);
    }
    for (size_t i = len; i-- > start;) {
        Vector2 c = center(g, s[i]);
        DrawCircleV(c, in_r, col_snake);
        if (i + 1 < len) DrawLineEx(c, center(g, s[i + 1]), in_w, col_snake);
    }

    Vector2 hc = center(g, s[0]);
    Dir d = g.dir();
    Vector2 fwd{1.0f, 0.0f};
    if (d == Dir::Up) fwd = {0.0f, -1.0f};
    else if (d == Dir::Down) fwd = {0.0f, 1.0f};
    else if (d == Dir::Left) fwd = {-1.0f, 0.0f};

    if (len >= 2) {
        Vector2 neck = center(g, s[1]);
        Vector2 back{hc.x - fwd.x * (cs * 0.16f), hc.y - fwd.y * (cs * 0.16f)};
        DrawLineEx(neck, back, out_w, col_ink);
        DrawLineEx(neck, back, in_w, col_snake);
    }

    bool vert = (d == Dir::Up || d == Dir::Down);
    float rx = vert ? (cs * 0.36f) : (cs * 0.45f);
    float ry = vert ? (cs * 0.45f) : (cs * 0.36f);
    float stroke = std::max(1.8f, cs * 0.068f);

    DrawEllipse(static_cast<int>(hc.x), static_cast<int>(hc.y), rx, ry, col_ink);
    DrawEllipse(static_cast<int>(hc.x), static_cast<int>(hc.y), rx - stroke, ry - stroke, col_head);

    if (cs >= 12.0f) {
        Vector2 side{-fwd.y, fwd.x};
        float erx = vert ? (cs * 0.072f) : (cs * 0.105f);
        float ery = vert ? (cs * 0.105f) : (cs * 0.072f);
        for (float sign : {-1.0f, 1.0f}) {
            Vector2 eye{
                hc.x + fwd.x * (cs * 0.14f) + side.x * (sign * cs * 0.17f),
                hc.y + fwd.y * (cs * 0.14f) + side.y * (sign * cs * 0.17f)
            };
            DrawEllipse(static_cast<int>(eye.x), static_cast<int>(eye.y), erx, ery, col_ink);
        }
    }
}

void View::draw_top(const Game& g, int score, int best, const HudState& hud, bool watching) const {
    DrawRectangle(0, 0, win_w, top_h, col_mat);
    DrawLine(0, top_h - 1, win_w, top_h - 1, col_div);
    DrawLine(left_w, 0, left_w, win_h, col_div);

    DrawTextEx(mono_bold_, TextFormat("Score %d / %d", score, g.max_score()),
               {float(pad), 13.0f}, 17.0f, 0.3f, col_ink);
    DrawTextEx(mono_, TextFormat("Best %d", best), {272.0f, 14.0f}, 15.0f, 0.3f, col_ink_mid);

    const char* n_tag = TextFormat("%d x %d", g.size(), g.size());
    Vector2 ns = MeasureTextEx(mono_, n_tag, 15.0f, 0.3f);
    DrawTextEx(mono_, n_tag, {float(left_w - pad) - ns.x, 14.0f}, 15.0f, 0.3f, col_ink_dim);

    const char* mode = hud.active ? "Stockfish"
                     : watching   ? "Neural Net (Watch)"
                                  : "Neural Net (Training)";
    DrawTextEx(mono_bold_, mode, {float(left_w + 16), 13.0f}, 17.0f, 0.3f, col_ink);
}

void View::draw_line_plot(Rectangle box, const char* title, const std::vector<float>& vals,
                          float max_fixed, const char* suffix) const {
    DrawRectangleRec(box, col_box);
    DrawRectangleLinesEx(box, 1.0f, col_div);

    DrawTextEx(mono_, title, {box.x + 8, box.y + 5}, 12.0f, 0.2f, col_ink_mid);

    float max_v = max_fixed;
    if (max_v <= 0.0f) {
        max_v = 1.0f;
        for (float v : vals) max_v = std::max(max_v, v);
    }

    const char* latest = vals.empty() ? "--" : TextFormat("%.1f%s", vals.back(), suffix);
    Vector2 ls = MeasureTextEx(mono_bold_, latest, 12.0f, 0.2f);
    DrawTextEx(mono_bold_, latest, {box.x + box.width - ls.x - 8, box.y + 5}, 12.0f, 0.2f, col_ink);

    float px = box.x + 8.0f;
    float py = box.y + 24.0f;
    float gw = box.width - 16.0f;
    float gh = box.height - 32.0f;

    for (int k = 1; k <= 3; ++k) {
        float gy = py + gh * (float(k) / 4.0f);
        DrawLineV({px, gy}, {px + gw, gy}, col_ref);
    }

    if (vals.size() < 2) {
        DrawTextEx(mono_, "Waiting for data...", {px + 4, py + gh * 0.42f}, 11.0f, 0.2f, col_ink_dim);
        return;
    }

    size_t n = vals.size();
    size_t step = (n > 220) ? (n / 200) : 1;
    size_t pts = (n + step - 1) / step;
    if (vals.back() != vals[(pts - 1) * step]) pts += 1;

    auto val_at = [&](size_t k) {
        size_t idx = std::min(k * step, n - 1);
        return vals[idx];
    };

    for (size_t i = 1; i < pts; ++i) {
        float x0 = px + (float(i - 1) / float(pts - 1)) * gw;
        float y0 = py + gh - std::clamp(val_at(i - 1) / max_v, 0.0f, 1.0f) * gh;
        float x1 = px + (float(i) / float(pts - 1)) * gw;
        float y1 = py + gh - std::clamp(val_at(i) / max_v, 0.0f, 1.0f) * gh;
        DrawLineEx({x0, y0}, {x1, y1}, 1.8f, col_ink);
    }

    DrawCircleV({px + gw, py + gh - std::clamp(vals.back() / max_v, 0.0f, 1.0f) * gh}, 3.0f, col_ink);
}

void View::draw_bar_plot(Rectangle box, const char* title, const std::vector<float>& vals) const {
    DrawRectangleRec(box, col_box);
    DrawRectangleLinesEx(box, 1.0f, col_div);

    DrawTextEx(mono_, title, {box.x + 8, box.y + 5}, 12.0f, 0.2f, col_ink_mid);

    float max_v = 1.0f;
    for (float v : vals) max_v = std::max(max_v, v);
    const char* latest = vals.empty() ? "--" : TextFormat("%.0f moves", vals.back());
    Vector2 ls = MeasureTextEx(mono_bold_, latest, 12.0f, 0.2f);
    DrawTextEx(mono_bold_, latest, {box.x + box.width - ls.x - 8, box.y + 5}, 12.0f, 0.2f, col_ink);

    float px = box.x + 8.0f;
    float py = box.y + 24.0f;
    float gw = box.width - 16.0f;
    float gh = box.height - 32.0f;

    DrawLineV({px, py + gh * 0.5f}, {px + gw, py + gh * 0.5f}, col_ref);

    if (vals.empty()) {
        DrawTextEx(mono_, "Waiting for data...", {px + 4, py + gh * 0.42f}, 11.0f, 0.2f, col_ink_dim);
        return;
    }

    size_t n = vals.size();
    float step = gw / float(std::max<size_t>(n, 1));
    float bw = std::max(1.5f, step - 1.5f);
    for (size_t i = 0; i < n; ++i) {
        float h = std::max(2.0f, (vals[i] / max_v) * gh);
        DrawRectangleRec({px + float(i) * step, py + gh - h, bw, h}, (i + 1 == n) ? col_ink : col_snake);
    }
}

void View::draw_btn(Rectangle r, const char* label, bool on) const {
    bool hov = CheckCollisionPointRec(GetMousePosition(), r);
    Color bg = on ? col_btn_on : (hov ? col_btn_hov : col_ink);
    DrawRectangleRec(r, bg);
    DrawRectangleLinesEx(r, 1.5f, col_ink_edge);

    Vector2 ts = MeasureTextEx(mono_bold_, label, 12.0f, 0.2f);
    DrawTextEx(mono_bold_, label, {r.x + (r.width - ts.x) * 0.5f, r.y + (r.height - ts.y) * 0.5f},
               12.0f, 0.2f, col_mat);
}

void View::draw_solver_panel(const Game& g, const HudState& hud, int spd, const char* msg) const {
    float x = float(left_w);
    DrawRectangle(left_w, top_h, panel_w, win_h - top_h, col_mat);

    float px = x + 16.0f;
    float w = float(panel_w - 32);

    DrawTextEx(mono_bold_, "Board size (2 to 200)", {px, float(top_h + 10)}, 12.0f, 0.2f, col_ink);
    Rectangle box = size_box();
    DrawRectangleRec(box, col_input);
    DrawRectangleLinesEx(box, 2.0f, col_ink);

    std::string shown = hud.editing_n ? hud.n_text : std::to_string(g.size());
    bool blink = hud.editing_n && (std::fmod(time_, 1.0f) < 0.55f);
    DrawTextEx(mono_bold_, "N", {box.x + 10, box.y + 7}, 15.0f, 0.3f, col_ink_mid);
    DrawTextEx(mono_bold_, shown.c_str(), {box.x + 32, box.y + 7}, 15.0f, 0.3f, col_ink);
    if (blink) {
        Vector2 tw = MeasureTextEx(mono_bold_, shown.c_str(), 15.0f, 0.3f);
        DrawRectangleRec({box.x + 34 + tw.x, box.y + 8, 7.0f, 14.0f}, col_ink);
    }
    if (!hud.editing_n) {
        Rectangle tag{box.x + box.width - 78.0f, box.y + 4.0f, 72.0f, box.height - 8.0f};
        DrawRectangleRec(tag, col_ink);
        const char* hint = "EDIT [N]";
        Vector2 hs = MeasureTextEx(mono_bold_, hint, 10.5f, 0.2f);
        DrawTextEx(mono_bold_, hint, {tag.x + (tag.width - hs.x) * 0.5f, tag.y + 5.5f}, 10.5f, 0.2f, col_mat);
    }

    float y = box.y + box.height + 10.0f;
    auto row = [&](const char* k, const char* v) {
        DrawTextEx(mono_, k, {px, y}, 12.5f, 0.2f, col_ink_mid);
        Vector2 vs = MeasureTextEx(mono_bold_, v, 13.0f, 0.2f);
        DrawTextEx(mono_bold_, v, {px + w - vs.x, y}, 13.0f, 0.2f, col_ink);
        y += 18.5f;
    };

    float fill = 100.0f * float(g.body().size()) / float(g.cells());
    row("Total boxes", TextFormat("%d", g.cells()));
    row("Board filled", TextFormat("%.1f%%", fill));
    DrawRectangleRec({px, y - 3, w, 4.0f}, col_div);
    DrawRectangleRec({px, y - 3, w * std::clamp(fill / 100.0f, 0.0f, 1.0f), 4.0f}, col_ink);
    y += 8.0f;

    row("Moves", TextFormat("%d", g.steps()));
    row("Lookahead", TextFormat("%d moves", hud.last_move.depth));
    row("Speed", hud.rate >= 1e6 ? TextFormat("%.2fM moves/s", hud.rate / 1e6) : TextFormat("%.0f moves/s", hud.rate));
    row("Wins", TextFormat("%d / %d (%.0f%%)", hud.wins, hud.played,
        hud.played > 0 ? 100.0f * float(hud.wins) / float(hud.played) : 0.0f));
    row("Last win", hud.wins > 0 ? TextFormat("%.2fs (%d mv)", hud.last_secs, hud.last_steps) : "--");
    row("Status", hud.last_move.label.empty() ? "Ready" : hud.last_move.label.c_str());

    y += 4.0f;
    draw_line_plot({px, y, w, 88.0f}, "Board filled (%)", hud.fill_hist, 100.0f, "%");
    y += 96.0f;
    draw_bar_plot({px, y, w, 82.0f}, "Moves per apple", hud.step_hist);

    const char* s_lbl = (spd == 0) ? "1x" : (spd == 1) ? "6x" : (spd == 2) ? "40x" : "Max";
    draw_btn(btn_rect(0), TextFormat("Speed: %s [Space]", s_lbl), spd == 3);
    draw_btn(btn_rect(1), TextFormat("Path: %s [V]", hud.show_path ? "On" : "Off"), hud.show_path);
    draw_btn(btn_rect(2), "Switch AI [E]");
    draw_btn(btn_rect(3), "Restart [R]");
    draw_btn(btn_rect(4), "Quit [Esc]");

    if (msg && msg[0] != '\0') {
        DrawTextEx(mono_bold_, msg, {px, float(win_h - 18)}, 11.5f, 0.2f, col_ink);
    }
}

void View::draw_net_panel(const Game& g, const Stats& st, float eps, int spd,
                          bool fast_train, const char* msg) const {
    float x = float(left_w);
    DrawRectangle(left_w, top_h, panel_w, win_h - top_h, col_mat);

    float px = x + 16.0f;
    float w = float(panel_w - 32);
    float y = float(top_h + 16);

    auto row = [&](const char* k, const char* v, Color vc) {
        DrawTextEx(mono_, k, {px, y}, 13.0f, 0.2f, col_ink_mid);
        Vector2 vs = MeasureTextEx(mono_bold_, v, 13.5f, 0.2f);
        DrawTextEx(mono_bold_, v, {px + w - vs.x, y}, 13.5f, 0.2f, vc);
        y += 22.0f;
    };

    row("Game", TextFormat("%d", st.games + 1), col_ink);
    row("Score", TextFormat("%d", g.score()), col_ink);
    row("Record", TextFormat("%d", st.record), col_ink);
    row("Avg (last 50)", TextFormat("%.2f", st.avg_recent(50)), col_ink);
    row("Avg (all)", TextFormat("%.2f", st.avg_all()), col_ink);
    row("Full wins", TextFormat("%d", st.wins), col_ink);
    row("Random moves", TextFormat("%.2f%%", (st.watching ? 0.0f : eps) * 100.0f), col_ink_mid);
    row("Last move", st.watching ? "AI brain" : (st.last_random ? "Random" : "AI brain"), col_ink);

    y += 8.0f;
    draw_line_plot({px, y, w, 180.0f}, "Average score (last 50)", st.avgs, 0.0f, "");

    const char* s_lbl = (spd == 0) ? "1x" : (spd == 1) ? "6x" : "40x";
    draw_btn(btn_rect(0), TextFormat("Speed: %s [Space]", s_lbl));
    draw_btn(btn_rect(1), fast_train ? "Stop Train [F]" : "Train +1000 [F]", fast_train);
    draw_btn(btn_rect(2), "Stockfish [E]");
    draw_btn(btn_rect(3), st.watching ? "Train Mode [M]" : "Watch Best [M]");
    draw_btn(btn_rect(4), "Save Progress [S]");

    if (msg && msg[0] != '\0') {
        DrawTextEx(mono_bold_, msg, {px, float(win_h - 18)}, 11.5f, 0.2f, col_ink);
    }
}

void View::render(const Game& g, const Stats& st, float eps, int spd,
                  bool fast_train, const HudState& hud, const char* msg) {
    BeginDrawing();
    ClearBackground(col_mat);

    draw_top(g, g.score(), hud.active ? g.max_score() : st.record, hud, st.watching);
    draw_board(g);

    if (hud.active && hud.show_path) draw_path(g, hud.last_move.path);
    if (!g.won()) draw_food(g, g.food());
    draw_snake(g);

    if (hud.active) draw_solver_panel(g, hud, spd, msg);
    else draw_net_panel(g, st, eps, spd, fast_train, msg);

    EndDrawing();
}
