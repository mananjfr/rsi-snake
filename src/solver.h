#pragma once

#include "game.h"
#include <cstdint>
#include <string>
#include <vector>

struct SolverMove {
    Dir dir = Dir::Right;
    int nodes = 0;
    int depth = 0;
    double micros = 0.0;
    bool replanned = false;
    bool shortcut = false;
    std::string label;
    std::vector<Pos> path;
};

class Solver {
public:
    explicit Solver(int n = Game::default_size);

    void reset();
    SolverMove pick(const Game& g, bool want_path = true, bool fast = false);
    bool check_cycle(const Game& g) const;
    Dir naive_move(const Game& g) const;

    void set_node_limit(int lim) { node_lim_ = lim; }

private:
    void build_cycle();
    void rebuild_pos();
    int fwd_dist(int a, int b) const;
    bool is_safe(const Game& g, Pos nh, bool eating) const;
    void maybe_flip_corner(const Game& g);
    bool repair_cycle10(const Game& g, Dir cand, int cur_dist, int& nodes, std::vector<int>& out);
    std::vector<Pos> bfs_food(const Game& g, int& nodes);

    int n_ = 10;
    int cells_ = 100;
    int cycle_len_ = 100;
    bool odd_ = false;

    int odd_p_ = -1;
    int odd_q_ = -1;
    int odd_active_ = -1;
    int odd_skip_ = -1;

    int node_lim_ = 2500;
    std::vector<int> next_;
    std::vector<int> rank_;

    std::vector<int> parent_;
    std::vector<int> queue_;
    std::vector<int> tmp_next_;
    std::vector<int> seen_;
    int stamp_ = 0;
};
