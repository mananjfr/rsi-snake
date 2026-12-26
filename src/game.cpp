#include "game.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace {
constexpr int bb_n = 10;
constexpr int bb_cells = 100;

constexpr u128 make_mask() {
    u128 m = 0;
    for (int i = 0; i < bb_cells; ++i) m |= (u128(1) << i);
    return m;
}
constexpr u128 make_not_left() {
    u128 m = 0;
    for (int y = 0; y < bb_n; ++y)
        for (int x = 1; x < bb_n; ++x) m |= (u128(1) << (y * bb_n + x));
    return m;
}
constexpr u128 make_not_right() {
    u128 m = 0;
    for (int y = 0; y < bb_n; ++y)
        for (int x = 0; x < bb_n - 1; ++x) m |= (u128(1) << (y * bb_n + x));
    return m;
}
constexpr u128 make_even() {
    u128 m = 0;
    for (int y = 0; y < bb_n; ++y)
        for (int x = 0; x < bb_n; ++x)
            if (((x + y) & 1) == 0) m |= (u128(1) << (y * bb_n + x));
    return m;
}

constexpr u128 full_mask = make_mask();
constexpr u128 not_left = make_not_left();
constexpr u128 not_right = make_not_right();
constexpr u128 even_mask = make_even();

inline u128 expand10(u128 m) {
    return (((m & not_right) << 1) |
            ((m & not_left) >> 1) |
            (m << bb_n) |
            (m >> bb_n)) & full_mask;
}

inline int pop128(u128 x) {
    return __builtin_popcountll(static_cast<unsigned long long>(x)) +
           __builtin_popcountll(static_cast<unsigned long long>(x >> 64));
}

struct BfsRes {
    int reached = 0;
    bool hit_tail = false;
    int tail_dist = -1;
    bool hit_food = false;
    int food_dist = -1;
    u128 seen = 0;
};

inline BfsRes bfs10(u128 head_bit, u128 blocked, u128 tail_bit, u128 food_bit, bool eating) {
    BfsRes r{};
    u128 empty = full_mask & ~blocked & ~head_bit;
    u128 seen = head_bit;
    u128 front = head_bit;
    int dist = 0;
    r.hit_food = eating;
    if (eating) r.food_dist = 0;

    while (front) {
        dist += 1;
        u128 nxt = expand10(front);
        if (!r.hit_tail && (nxt & tail_bit)) {
            r.hit_tail = true;
            r.tail_dist = dist;
        }
        front = nxt & empty & ~seen;
        if (!r.hit_food && (front & food_bit)) {
            r.hit_food = true;
            r.food_dist = dist;
        }
        seen |= front;
    }
    r.seen = seen & ~head_bit;
    r.reached = pop128(r.seen);
    return r;
}
}

Dir turn_left(Dir d) {
    switch (d) {
        case Dir::Up:    return Dir::Left;
        case Dir::Left:  return Dir::Down;
        case Dir::Down:  return Dir::Right;
        case Dir::Right: return Dir::Up;
    }
    return d;
}

Dir turn_right(Dir d) {
    switch (d) {
        case Dir::Up:    return Dir::Right;
        case Dir::Right: return Dir::Down;
        case Dir::Down:  return Dir::Left;
        case Dir::Left:  return Dir::Up;
    }
    return d;
}

Dir dir_between(const Pos& from, const Pos& to) {
    if (to.x > from.x) return Dir::Right;
    if (to.x < from.x) return Dir::Left;
    if (to.y > from.y) return Dir::Down;
    return Dir::Up;
}

Game::Game(int n)
    : n_(std::max(2, n)),
      cells_(n_ * n_),
      start_len_(std::min(3, n_)),
      use_bb_(n_ == bb_n),
      occ_(cells_, 0),
      free_list_(cells_, 0),
      free_idx_(cells_, 0),
      rng_(std::random_device{}()) {
    reset();
}

Game::Game(int n, uint64_t seed)
    : n_(std::max(2, n)),
      cells_(n_ * n_),
      start_len_(std::min(3, n_)),
      use_bb_(n_ == bb_n),
      occ_(cells_, 0),
      free_list_(cells_, 0),
      free_idx_(cells_, 0),
      rng_(static_cast<std::mt19937::result_type>(seed)) {
    reset();
}

void Game::occupy(int cid) {
    occ_[cid] = 1;
    if (use_bb_) body_mask_ |= bit(cid);
    int idx = free_idx_[cid];
    int last = free_list_.back();
    free_list_[idx] = last;
    free_idx_[last] = idx;
    free_list_.pop_back();
    free_idx_[cid] = -1;
}

void Game::vacate(int cid) {
    occ_[cid] = 0;
    if (use_bb_) body_mask_ &= ~bit(cid);
    free_idx_[cid] = static_cast<int>(free_list_.size());
    free_list_.push_back(cid);
}

void Game::reset() {
    body_.clear();
    std::fill(occ_.begin(), occ_.end(), 0);
    free_list_.resize(cells_);
    free_idx_.resize(cells_);
    for (int i = 0; i < cells_; ++i) {
        free_list_[i] = i;
        free_idx_[i] = i;
    }
    body_mask_ = 0;

    for (int x = start_len_ - 1; x >= 0; --x) {
        Pos p{x, 0};
        body_.push_back(p);
        occupy(id(p));
    }

    dir_ = Dir::Right;
    next_dir_ = Dir::Right;
    score_ = 0;
    steps_ = 0;
    hunger_ = 0;
    over_ = false;
    won_ = false;

    spawn_food();
}

int Game::max_hunger() const {
    return std::max(cells_ * 4, 60 * static_cast<int>(body_.size()));
}

void Game::set_dir(Dir d) {
    if ((dir_ == Dir::Up && d == Dir::Down) ||
        (dir_ == Dir::Down && d == Dir::Up) ||
        (dir_ == Dir::Left && d == Dir::Right) ||
        (dir_ == Dir::Right && d == Dir::Left)) {
        return;
    }
    next_dir_ = d;
}

Pos Game::next_pos(const Pos& from, Dir d) const {
    Pos p = from;
    switch (d) {
        case Dir::Up:    p.y -= 1; break;
        case Dir::Down:  p.y += 1; break;
        case Dir::Left:  p.x -= 1; break;
        case Dir::Right: p.x += 1; break;
    }
    return p;
}

bool Game::is_occupied(const Pos& p) const {
    if (!in_bounds(p)) return true;
    return occ_[id(p)] != 0;
}

bool Game::is_danger(const Pos& p) const {
    if (!in_bounds(p)) return true;
    if (occ_[id(p)] == 0) return false;
    if (p != food_ && p == body_.back()) return false;
    return true;
}

MoveCheck Game::check_move(Dir d, bool look_two) const {
    MoveCheck out{};
    Pos head = body_.front();
    Pos nh = next_pos(head, d);
    if (is_danger(nh)) {
        out.danger = true;
        return out;
    }

    bool eating = (nh == food_);
    size_t next_len = eating ? (body_.size() + 1) : body_.size();
    if (static_cast<int>(next_len) >= cells_) {
        out.free_ratio = 1.0f;
        out.reaches_tail = true;
        out.reaches_food = true;
        out.food_dist = 0;
        out.tail_dist = 1;
        out.tail_safe_2 = true;
        out.parity = 1.0f;
        return out;
    }

    if (use_bb_) {
        u128 old_tail = bit(id(body_.back()));
        u128 new_tail = eating ? old_tail : bit(id(body_[body_.size() - 2]));
        u128 nh_bit = bit(id(nh));
        u128 blocked = eating ? body_mask_ : (body_mask_ & ~old_tail);

        u128 empty = full_mask & ~blocked & ~nh_bit;
        u128 passable = empty | nh_bit | new_tail;
        out.open_neighbors = pop128(expand10(nh_bit) & empty);

        BfsRes r = bfs10(nh_bit, blocked, new_tail, food_bit_, eating);
        int rem = std::max(1, bb_cells - static_cast<int>(next_len));
        out.free_ratio = std::min(1.0f, float(r.reached) / float(rem));
        out.reaches_tail = r.hit_tail;
        out.tail_dist = r.tail_dist;
        out.reaches_food = r.hit_food;
        out.food_dist = r.food_dist;

        if (r.reached > 0) {
            int ev = pop128(r.seen & even_mask);
            int od = r.reached - ev;
            out.parity = 1.0f - float(std::abs(ev - od)) / float(r.reached);
        }

        u128 suspect = expand10(bit(id(head)) | nh_bit) & empty & ~food_bit_;
        while (suspect) {
            u128 one = suspect & (~suspect + 1);
            suspect ^= one;
            u128 nb = expand10(one) & passable;
            int exits = pop128(nb);
            if (exits == 0 || (exits == 1 && (nb & nh_bit) == 0)) {
                out.dead_hole = true;
                break;
            }
        }

        if (look_two && out.reaches_tail) {
            Dir dirs[3] = {d, turn_left(d), turn_right(d)};
            u128 blocked2_base = blocked | nh_bit;
            Pos tail1 = eating ? body_.back() : body_[body_.size() - 2];

            for (Dir d2 : dirs) {
                Pos p2 = next_pos(nh, d2);
                if (!in_bounds(p2)) continue;
                u128 b2 = bit(id(p2));
                bool eat2 = (b2 == food_bit_) && !eating;
                u128 solid2 = eat2 ? blocked2_base : (blocked2_base & ~new_tail);
                if (solid2 & b2) continue;

                size_t len2 = eat2 ? (next_len + 1) : next_len;
                if (static_cast<int>(len2) >= bb_cells) {
                    out.tail_safe_2 = true;
                    break;
                }
                Pos tail2 = eat2 ? tail1 : (eating ? body_[body_.size() - 2] : body_[body_.size() - 3]);
                BfsRes r2 = bfs10(b2, solid2, bit(id(tail2)), food_bit_, eat2 || eating);
                int rem2 = std::max(1, bb_cells - static_cast<int>(len2));
                if (r2.hit_tail && r2.reached == rem2) {
                    out.tail_safe_2 = true;
                    break;
                }
            }
        }
        return out;
    }

    out.free_ratio = 1.0f;
    out.reaches_tail = true;
    out.reaches_food = true;
    out.food_dist = std::abs(nh.x - food_.x) + std::abs(nh.y - food_.y);
    out.tail_dist = 1;
    out.open_neighbors = 2;
    return out;
}

Game::Features Game::features_for(Dir d) const {
    Features f{};
    float full = float(body_.size()) / float(cells_);
    float h_ratio = float(hunger_) / float(std::max(1, max_hunger()));

    MoveCheck mc = check_move(d, true);
    if (mc.danger) {
        f[0] = 1.0f;
        f[13] = full;
        f[14] = h_ratio;
        return f;
    }

    Pos head = body_.front();
    Pos nh = next_pos(head, d);
    bool eating = (nh == food_);
    bool is_win = eating && (static_cast<int>(body_.size()) + 1 >= cells_);

    int cur_man = std::abs(head.x - food_.x) + std::abs(head.y - food_.y);
    int nxt_man = std::abs(nh.x - food_.x) + std::abs(nh.y - food_.y);

    f[0]  = 0.0f;
    f[1]  = eating ? 1.0f : 0.0f;
    f[2]  = is_win ? 1.0f : 0.0f;
    f[3]  = mc.free_ratio;
    f[4]  = (mc.free_ratio >= 0.999f) ? 1.0f : 0.0f;
    f[5]  = mc.reaches_tail ? 1.0f : 0.0f;
    f[6]  = mc.reaches_food ? 1.0f : 0.0f;
    f[7]  = (nxt_man < cur_man) ? 1.0f : 0.0f;
    f[8]  = eating ? 1.0f : (mc.reaches_food ? (1.0f / (1.0f + 0.1f * float(mc.food_dist))) : 0.0f);
    f[9]  = mc.reaches_tail ? std::min(1.0f, float(mc.tail_dist) / float(std::max(1, int(body_.size())))) : 0.0f;
    f[10] = std::min(1.0f, float(mc.open_neighbors) / 3.0f);
    f[11] = (!is_win && mc.open_neighbors == 0) ? 1.0f : 0.0f;
    f[12] = (nh.x == 0 || nh.x == n_ - 1 || nh.y == 0 || nh.y == n_ - 1) ? 1.0f : 0.0f;
    f[13] = full;
    f[14] = h_ratio;
    f[15] = mc.dead_hole ? 1.0f : 0.0f;
    f[16] = mc.parity;
    f[17] = mc.tail_safe_2 ? 1.0f : 0.0f;
    f[18] = (mc.reaches_tail && mc.reaches_food) ? 1.0f : 0.0f;
    return f;
}

Game::ActionObs Game::obs() const {
    return {
        features_for(dir_),
        features_for(turn_left(dir_)),
        features_for(turn_right(dir_))
    };
}

void Game::spawn_food() {
    if (free_list_.empty()) {
        won_ = true;
        over_ = true;
        food_bit_ = 0;
        return;
    }

    std::uniform_int_distribution<size_t> dist(0, free_list_.size() - 1);
    int cid = free_list_[dist(rng_)];
    food_ = pos(cid);
    food_bit_ = use_bb_ ? bit(cid) : 0;
}

StepInfo Game::step_action(int act) {
    if (act == static_cast<int>(Move::Left)) next_dir_ = turn_left(dir_);
    else if (act == static_cast<int>(Move::Right)) next_dir_ = turn_right(dir_);
    else next_dir_ = dir_;
    return step();
}

StepInfo Game::step_dir(Dir d) {
    set_dir(d);
    return step();
}

StepInfo Game::step() {
    StepInfo res{};
    if (over_) {
        res.done = true;
        return res;
    }

    dir_ = next_dir_;
    steps_ += 1;
    hunger_ += 1;

    Pos nh = next_pos(body_.front(), dir_);
    if (is_danger(nh)) {
        over_ = true;
        res.reward = -15.0f;
        res.done = true;
        return res;
    }

    bool eating = (nh == food_);
    int hid = id(nh);

    if (!eating) {
        Pos tail = body_.back();
        body_.pop_back();
        vacate(id(tail));
    }

    body_.push_front(nh);
    occupy(hid);

    if (eating) {
        score_ += 1;
        hunger_ = 0;
        res.ate = true;
        spawn_food();
        if (won_) {
            res.reward = 100.0f;
            res.won = true;
            res.done = true;
        } else {
            res.reward = 10.0f;
        }
        return res;
    }

    if (hunger_ > n_ * 3) {
        res.reward = -0.02f;
    }

    if (hunger_ >= max_hunger()) {
        over_ = true;
        res.reward = -15.0f;
        res.starved = true;
        res.done = true;
    }

    return res;
}
