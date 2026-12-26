#include "trainer.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>

namespace fs = std::filesystem;

int Trainer::default_threads() {
    unsigned int hw = std::thread::hardware_concurrency();
    if (hw <= 1) return 1;
    return static_cast<int>(std::min(6u, hw - 1));
}

float Stats::avg_all() const {
    if (games == 0) return 0.0f;
    return float(total_score) / float(games);
}

float Stats::avg_recent(size_t win) const {
    if (scores.empty()) return 0.0f;
    size_t n = std::min(win, scores.size());
    size_t start = scores.size() - n;
    long long sum = 0;
    for (size_t i = start; i < scores.size(); ++i) sum += scores[i];
    return float(sum) / float(n);
}

Trainer::Trainer(const std::string& dir) : dir_(dir) {
    ensure_dir();
}

void Trainer::ensure_dir() const {
    std::error_code ec;
    fs::create_directories(dir_, ec);
}

StepInfo Trainer::step(bool train) {
    if (game_.over()) game_.reset();

    ActionObs obs = game_.obs();
    bool rnd = false;
    int act = agent_.act(obs, train, rnd);

    StepInfo res = game_.step_action(act);
    ActionObs nobs = res.done ? ActionObs{} : game_.obs();
    stats_.last_random = rnd;

    if (train) {
        agent_.store(obs, act, res.reward, nobs, res.done);
        agent_.maybe_train();
    }

    if (res.done) {
        on_game_end(game_.score(), res.won, train);
        if (train) {
            log_row(game_.score(), game_.steps(), res.won, res.starved);
            agent_.decay_eps();
        }
    }
    return res;
}

void Trainer::on_game_end(int sc, bool won, bool train) {
    if (!train) {
        stats_.record = std::max(stats_.record, sc);
        if (won) stats_.wins += 1;
        return;
    }

    stats_.games += 1;
    stats_.total_score += sc;
    if (won) stats_.wins += 1;

    stats_.scores.push_back(sc);
    stats_.avgs.push_back(stats_.avg_recent(50));

    if (stats_.scores.size() > 2000) {
        stats_.scores.erase(stats_.scores.begin());
        stats_.avgs.erase(stats_.avgs.begin());
    }

    if (sc > stats_.record) stats_.record = sc;

    if (stats_.games >= 50) {
        float a50 = stats_.avg_recent(50);
        if (a50 > stats_.best_avg50) {
            stats_.best_avg50 = a50;
            save_best();
        }
    } else if (sc == stats_.record) {
        save_best();
    }
}

void Trainer::log_row(int sc, int steps, bool won, bool starved) {
    if (!csv_.is_open()) {
        bool header = !fs::exists(log_path());
        csv_.open(log_path(), std::ios::app);
        if (!csv_) return;
        if (header) csv_ << "game,score,avg50,avg_all,record,epsilon,steps,won,starved\n";
    }

    csv_ << stats_.games << ','
         << sc << ','
         << stats_.avg_recent(50) << ','
         << stats_.avg_all() << ','
         << stats_.record << ','
         << agent_.eps() << ','
         << steps << ','
         << (won ? 1 : 0) << ','
         << (starved ? 1 : 0) << '\n';

    if ((stats_.games % 100) == 0) csv_.flush();
}

namespace {
struct Rollout {
    std::vector<Sample> samples;
    struct Ep { int score; int steps; bool won; bool starved; };
    std::vector<Ep> eps;
};
}

void Trainer::train_headless(int count, int threads, bool quiet,
                             std::atomic<bool>* stop,
                             const std::function<void(int, const Stats&, float)>& on_batch) {
    ensure_dir();
    if (threads <= 0) threads = default_threads();
    threads = std::max(1, std::min(threads, 8));

    auto t0 = std::chrono::steady_clock::now();
    int start_g = stats_.games;
    int target_g = start_g + count;
    int next_log = start_g + ((count >= 2000) ? 500 : 100);

    std::vector<Rollout> buf(threads);
    std::random_device rd;
    std::vector<uint64_t> seeds(threads);
    for (int t = 0; t < threads; ++t) {
        seeds[t] = (uint64_t(rd()) << 32) ^ uint64_t(rd() + t * 2654435761u);
    }

    while (stats_.games < target_g && !(stop && stop->load())) {
        int rem = target_g - stats_.games;
        int batch = std::min(rem, threads * 2);
        int active = std::min(threads, batch);

        Net snap = agent_.copy_net();
        float eps = agent_.eps();

        auto worker = [&](int tid, int mine) {
            Rollout& out = buf[tid];
            out.samples.clear();
            out.eps.clear();
            std::mt19937 rng(static_cast<std::mt19937::result_type>(seeds[tid]++));
            std::uniform_real_distribution<float> u(0.0f, 1.0f);
            std::uniform_int_distribution<int> ad(0, 2);

            Game g(Game::default_size, seeds[tid] * 0x9e3779b97f4a7c15ULL);
            for (int e = 0; e < mine; ++e) {
                g.reset();
                while (!g.over()) {
                    ActionObs o = g.obs();
                    int a = 0;
                    if (u(rng) < eps) {
                        a = ad(rng);
                    } else {
                        float q0 = snap.eval(o[0]);
                        float q1 = snap.eval(o[1]);
                        float q2 = snap.eval(o[2]);
                        float bq = q0;
                        if (q1 > bq) { a = 1; bq = q1; }
                        if (q2 > bq) a = 2;
                    }
                    StepInfo r = g.step_action(a);
                    ActionObs no = r.done ? ActionObs{} : g.obs();
                    out.samples.push_back(Sample{o, a, r.reward, no, r.done});
                    if (r.done) out.eps.push_back({g.score(), g.steps(), r.won, r.starved});
                }
            }
        };

        if (active == 1) {
            worker(0, batch);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(active);
            int base = batch / active;
            int extra = batch % active;
            for (int t = 0; t < active; ++t) pool.emplace_back(worker, t, base + (t < extra ? 1 : 0));
            for (auto& th : pool) th.join();
        }

        size_t n_steps = 0;
        for (int t = 0; t < active; ++t) {
            for (const auto& sp : buf[t].samples) {
                agent_.store(sp.obs, sp.act, sp.reward, sp.next_obs, sp.done);
                n_steps += 1;
            }
            for (const auto& ep : buf[t].eps) {
                on_game_end(ep.score, ep.won, true);
                log_row(ep.score, ep.steps, ep.won, ep.starved);
                agent_.decay_eps();
            }
        }

        int updates = std::min(400, std::max(1, static_cast<int>(n_steps / Agent::train_every)));
        for (int i = 0; i < updates; ++i) agent_.train_batch();

        if (on_batch) on_batch(stats_.games - start_g, stats_, agent_.eps());

        if (!quiet && (stats_.games >= next_log || stats_.games == target_g)) {
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double gps = (secs > 0.001) ? double(stats_.games - start_g) / secs : 0.0;
            std::printf("game %5d | record %2d | avg50 %5.2f | eps %5.2f%% | wins %d | %.2fs (%.0f g/s)\n",
                        stats_.games, stats_.record, stats_.avg_recent(50),
                        agent_.eps() * 100.0f, stats_.wins, secs, gps);
            std::fflush(stdout);
            while (next_log <= stats_.games) next_log += (count >= 2000) ? 500 : 100;
        }
    }

    if (csv_.is_open()) csv_.flush();
    if (!quiet) {
        save_ckpt();
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("saved (%d threads, %.2fs, %.0f g/s)\n", threads, secs,
                    secs > 0.001 ? count / secs : 0.0);
    }
}

void Trainer::eval(int count, int threads) {
    if (threads <= 0) threads = default_threads();
    threads = std::max(1, std::min(threads, std::min(8, count)));

    auto t0 = std::chrono::steady_clock::now();
    Net snap = agent_.copy_net();

    struct Part { long long total = 0, steps = 0; int best = 0, worst = 999999, wins = 0, starved = 0, near = 0; };
    std::vector<Part> parts(threads);
    std::random_device rd;

    auto worker = [&](int tid, int mine) {
        std::mt19937 gen(rd() + tid * 9973);
        Game g(Game::default_size, gen());
        Part& p = parts[tid];
        for (int i = 0; i < mine; ++i) {
            g.reset();
            while (!g.over()) {
                ActionObs o = g.obs();
                float q0 = snap.eval(o[0]);
                float q1 = snap.eval(o[1]);
                float q2 = snap.eval(o[2]);
                int a = 0;
                float bq = q0;
                if (q1 > bq) { a = 1; bq = q1; }
                if (q2 > bq) a = 2;
                StepInfo r = g.step_action(a);
                if (r.done) {
                    if (r.won) p.wins += 1;
                    if (r.starved) p.starved += 1;
                    if (!r.won && g.score() >= 80) p.near += 1;
                }
            }
            p.total += g.score();
            p.steps += g.steps();
            p.best = std::max(p.best, g.score());
            p.worst = std::min(p.worst, g.score());
        }
    };

    std::vector<std::thread> pool;
    int base = count / threads;
    int extra = count % threads;
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker, t, base + (t < extra ? 1 : 0));
    for (auto& th : pool) th.join();

    long long total = 0, steps = 0;
    int best = 0, worst = 999999, wins = 0, starved = 0, near = 0;
    for (const auto& p : parts) {
        total += p.total;
        steps += p.steps;
        best = std::max(best, p.best);
        worst = std::min(worst, p.worst);
        wins += p.wins;
        starved += p.starved;
        near += p.near;
    }

    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("eval %d games in %.2fs (%.0f g/s): avg %.2f | min %d | max %d | wins %d/%d (%.1f%%) | 80+ %d | starved %d | steps %.0f\n",
                count, secs, secs > 0.001 ? count / secs : 0.0,
                count > 0 ? float(total) / count : 0.0f, worst, best,
                wins, count, count > 0 ? 100.0f * wins / count : 0.0f,
                near, starved, count > 0 ? float(steps) / count : 0.0f);
}

bool Trainer::save_best() const {
    ensure_dir();
    return agent_.save_model(best_path());
}

bool Trainer::load_best() {
    return agent_.load_model(best_path());
}

bool Trainer::save_ckpt() const {
    ensure_dir();
    if (csv_.is_open()) csv_.flush();
    std::ofstream os(ckpt_path());
    if (!os) return false;
    os << stats_.games << ' ' << stats_.record << ' ' << stats_.wins << ' ' << stats_.total_score << '\n';
    os << stats_.scores.size() << '\n';
    for (int s : stats_.scores) os << s << ' ';
    os << '\n';
    agent_.write_ckpt(os);
    return os.good();
}

bool Trainer::load_ckpt() {
    std::ifstream is(ckpt_path());
    if (!is) return false;
    int g = 0, rec = 0, w = 0;
    long long tot = 0;
    size_t n = 0;
    if (!(is >> g >> rec >> w >> tot >> n)) return false;

    std::vector<int> hist(n);
    for (size_t i = 0; i < n; ++i) {
        if (!(is >> hist[i])) return false;
    }
    if (!agent_.read_ckpt(is)) return false;

    stats_.games = g;
    stats_.record = rec;
    stats_.wins = w;
    stats_.total_score = tot;
    stats_.scores = std::move(hist);
    stats_.avgs.clear();
    stats_.best_avg50 = 0.0f;
    long long run = 0;
    for (size_t i = 0; i < stats_.scores.size(); ++i) {
        run += stats_.scores[i];
        if (i >= 50) run -= stats_.scores[i - 50];
        float a = float(run) / float(std::min(i + 1, size_t(50)));
        stats_.avgs.push_back(a);
        if (i >= 49 && a > stats_.best_avg50) stats_.best_avg50 = a;
    }
    return true;
}
