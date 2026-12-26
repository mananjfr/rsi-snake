#pragma once

#include "game.h"
#include "net.h"
#include <atomic>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

struct Stats {
    int games = 0;
    int record = 0;
    float best_avg50 = 0.0f;
    int wins = 0;
    long long total_score = 0;
    bool last_random = true;
    bool watching = false;

    std::vector<int> scores;
    std::vector<float> avgs;

    float avg_all() const;
    float avg_recent(size_t win = 50) const;
};

class Trainer {
public:
    explicit Trainer(const std::string& dir = "saves");

    void ensure_dir() const;
    StepInfo step(bool train);
    void train_headless(int count, int threads = 0, bool quiet = false,
                        std::atomic<bool>* stop = nullptr,
                        const std::function<void(int, const Stats&, float)>& on_batch = nullptr);
    void eval(int count, int threads = 0);

    bool save_best() const;
    bool load_best();
    bool save_ckpt() const;
    bool load_ckpt();

    static int default_threads();

    std::string best_path() const { return dir_ + "/best_model.txt"; }
    std::string ckpt_path() const { return dir_ + "/checkpoint.txt"; }
    std::string log_path() const { return dir_ + "/training_log.csv"; }

    Game& game() { return game_; }
    const Game& game() const { return game_; }
    Agent& agent() { return agent_; }
    const Agent& agent() const { return agent_; }
    Stats& stats() { return stats_; }
    const Stats& stats() const { return stats_; }

private:
    void on_game_end(int final_score, bool won, bool train);
    void log_row(int final_score, int steps, bool won, bool starved);

    std::string dir_;
    Game game_;
    Agent agent_;
    Stats stats_;
    mutable std::ofstream csv_;
};
