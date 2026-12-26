#pragma once

#include "game.h"
#include <array>
#include <cstddef>
#include <istream>
#include <ostream>
#include <random>
#include <string>
#include <vector>

using ActionObs = Game::ActionObs;
using Features = Game::Features;

struct Sample {
    ActionObs obs{};
    int act = 0;
    float reward = 0.0f;
    ActionObs next_obs{};
    bool done = false;
};

class Net {
public:
    static constexpr int in_size = Game::feature_count;
    static constexpr int hidden = 64;

    Net();

    float eval(const Features& f) const;
    float eval_cached(const Features& f, std::array<float, hidden>& h_out) const;

    std::array<std::array<float, in_size>, hidden> w1{};
    std::array<float, hidden> b1{};
    std::array<float, hidden> w2{};
    float b2 = 0.0f;

    void zero();
    void save(std::ostream& os) const;
    bool load(std::istream& is);
};

class Agent {
public:
    static constexpr size_t mem_cap = 60000;
    static constexpr size_t batch_size = 128;
    static constexpr int train_every = 8;
    static constexpr float gamma = 0.95f;
    static constexpr float lr = 0.002f;
    static constexpr float eps_start = 0.90f;
    static constexpr float eps_end = 0.002f;
    static constexpr float eps_decay = 0.985f;
    static constexpr int sync_every = 200;

    Agent();

    int act(const ActionObs& obs, bool explore, bool& random_pick);
    void store(const ActionObs& obs, int act, float reward, const ActionObs& next_obs, bool done);
    float maybe_train();
    float train_batch();
    void decay_eps();

    Net copy_net() const { return policy_; }

    bool save_model(const std::string& path) const;
    bool load_model(const std::string& path);

    void write_ckpt(std::ostream& os) const;
    bool read_ckpt(std::istream& is);

    float eps() const { return eps_; }

private:
    Net policy_;
    Net target_;
    Net m_{};
    Net v_{};
    float b1_pow_ = 1.0f;
    float b2_pow_ = 1.0f;

    std::vector<Sample> mem_;
    size_t pos_ = 0;
    int seen_ = 0;

    float eps_ = eps_start;
    int updates_ = 0;
    std::mt19937 rng_;
};
