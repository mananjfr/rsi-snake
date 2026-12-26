#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <random>
#include <vector>

using u128 = __uint128_t;

struct Pos {
    int x;
    int y;
    bool operator==(const Pos& other) const {
        return x == other.x && y == other.y;
    }
    bool operator!=(const Pos& other) const {
        return !(*this == other);
    }
};

enum class Dir { Up, Down, Left, Right };
enum class Move { Straight = 0, Left = 1, Right = 2 };

Dir turn_left(Dir d);
Dir turn_right(Dir d);
Dir dir_between(const Pos& from, const Pos& to);

struct StepInfo {
    float reward = 0.0f;
    bool done = false;
    bool ate = false;
    bool starved = false;
    bool won = false;
};

struct MoveCheck {
    bool danger = false;
    float free_ratio = 0.0f;
    bool reaches_tail = false;
    bool reaches_food = false;
    int food_dist = -1;
    int tail_dist = -1;
    int open_neighbors = 0;
    bool dead_hole = false;
    float parity = 1.0f;
    bool tail_safe_2 = false;
};

class Game {
public:
    static constexpr int default_size = 10;
    static constexpr int feature_count = 19;
    static constexpr int action_count = 3;

    using Features = std::array<float, feature_count>;
    using ActionObs = std::array<Features, action_count>;

    explicit Game(int n = default_size);
    Game(int n, uint64_t seed);

    void reset();
    void set_dir(Dir d);
    StepInfo step();
    StepInfo step_action(int act);
    StepInfo step_dir(Dir d);

    ActionObs obs() const;
    Features features_for(Dir d) const;

    bool is_danger(const Pos& p) const;
    bool is_occupied(const Pos& p) const;
    MoveCheck check_move(Dir d, bool look_two = true) const;
    Pos next_pos(const Pos& from, Dir d) const;
    bool in_bounds(const Pos& p) const {
        return p.x >= 0 && p.x < n_ && p.y >= 0 && p.y < n_;
    }

    int size() const { return n_; }
    int cells() const { return cells_; }
    int start_len() const { return start_len_; }
    int max_score() const { return cells_ - start_len_; }
    int id(const Pos& p) const { return p.y * n_ + p.x; }
    Pos pos(int cell_id) const { return Pos{cell_id % n_, cell_id / n_}; }

    const std::deque<Pos>& body() const { return body_; }
    Pos food() const { return food_; }
    Dir dir() const { return dir_; }
    int score() const { return score_; }
    int steps() const { return steps_; }
    int hunger() const { return hunger_; }
    int max_hunger() const;
    bool over() const { return over_; }
    bool won() const { return won_; }
    u128 body_mask() const { return body_mask_; }
    u128 food_bit() const { return food_bit_; }
    const std::vector<uint8_t>& grid() const { return occ_; }

private:
    static inline u128 bit(int cell_id) { return u128(1) << cell_id; }
    void occupy(int cell_id);
    void vacate(int cell_id);
    void spawn_food();

    int n_ = default_size;
    int cells_ = default_size * default_size;
    int start_len_ = 3;
    bool use_bb_ = true;

    std::deque<Pos> body_;
    std::vector<uint8_t> occ_;
    std::vector<int> free_list_;
    std::vector<int> free_idx_;

    u128 body_mask_ = 0;
    Pos food_{};
    u128 food_bit_ = 0;

    Dir dir_ = Dir::Right;
    Dir next_dir_ = Dir::Right;
    int score_ = 0;
    int steps_ = 0;
    int hunger_ = 0;
    bool over_ = false;
    bool won_ = false;
    std::mt19937 rng_;
};
