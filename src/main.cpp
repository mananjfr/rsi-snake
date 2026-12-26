#include "raylib.h"
#include "solver.h"
#include "trainer.h"
#include "view.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static void usage() {
    std::printf(
        "usage: snake [options]\n"
        "  --board N      starting grid size (2..200, default 10)\n"
        "  --bench N      benchmark naive cycle vs Stockfish for N games\n"
        "  --pure         open neural network mode (10x10)\n"
        "  --watch        load saves/best_model.txt\n"
        "  --resume       load saves/checkpoint.txt\n"
        "  --train N      train neural network headless for N games\n"
        "  --eval N       evaluate saves/best_model.txt for N games\n"
        "  --threads T    worker threads (default %d)\n"
        "  --save-dir D   checkpoint directory (default saves)\n",
        Trainer::default_threads()
    );
}

static void run_bench(int n, int games, int threads) {
    if (threads <= 0) threads = Trainer::default_threads();
    threads = std::max(1, std::min(threads, std::min(8, games)));

    struct Tally {
        int wins = 0, deaths = 0, starved = 0, bad_cycle = 0;
        long long score = 0, steps = 0;
        int min_s = 9999999, max_s = 0, repairs = 0;
    };

    auto test = [&](const char* name, bool smart) {
        std::vector<Tally> parts(threads);
        auto t0 = std::chrono::steady_clock::now();
        std::random_device rd;

        auto work = [&](int tid, int mine) {
            Tally& t = parts[tid];
            std::mt19937 gen(rd() + tid * 7919u + (smart ? 1337u : 17u));
            Game g(n, gen());
            Solver s(n);
            bool verify = (n <= 20);

            for (int i = 0; i < mine; ++i) {
                g.reset();
                s.reset();
                while (!g.over()) {
                    if (smart) {
                        SolverMove m = s.pick(g, false, n > 10);
                        if (m.replanned) t.repairs += 1;
                        StepInfo r = g.step_dir(m.dir);
                        if (verify && !r.done && !s.check_cycle(g)) t.bad_cycle += 1;
                        if (r.done) {
                            if (r.won) t.wins += 1;
                            else if (r.starved) t.starved += 1;
                            else t.deaths += 1;
                        }
                    } else {
                        StepInfo r = g.step_dir(s.naive_move(g));
                        if (r.done) {
                            if (r.won) t.wins += 1;
                            else if (r.starved) t.starved += 1;
                            else t.deaths += 1;
                        }
                    }
                }
                t.score += g.score();
                t.steps += g.steps();
                t.min_s = std::min(t.min_s, g.score());
                t.max_s = std::max(t.max_s, g.score());
            }
        };

        std::vector<std::thread> pool;
        int base = games / threads, extra = games % threads;
        for (int i = 0; i < threads; ++i) pool.emplace_back(work, i, base + (i < extra ? 1 : 0));
        for (auto& th : pool) th.join();

        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        Tally tot{};
        tot.min_s = 9999999;
        for (const auto& p : parts) {
            tot.wins += p.wins;
            tot.deaths += p.deaths;
            tot.starved += p.starved;
            tot.bad_cycle += p.bad_cycle;
            tot.score += p.score;
            tot.steps += p.steps;
            tot.repairs += p.repairs;
            tot.min_s = std::min(tot.min_s, p.min_s);
            tot.max_s = std::max(tot.max_s, p.max_s);
        }

        std::printf("%s n=%d: %d games in %.2fs (%.1f g/s, %.2fM mv/s) | wins %d/%d (%.2f%%) | deaths %d | starved %d | bad %d | avg steps %.0f | repairs %d\n",
                    name, n, games, secs,
                    secs > 0.0001 ? games / secs : 0.0,
                    secs > 0.0001 ? tot.steps / secs / 1e6 : 0.0,
                    tot.wins, games, 100.0 * tot.wins / games,
                    tot.deaths, tot.starved, tot.bad_cycle,
                    double(tot.steps) / games, tot.repairs);
    };

    test("naive", false);
    test("solver", true);
}

int main(int argc, char** argv) {
    bool resume = false, watch = false, pure = false;
    int n = Game::default_size;
    int bench_n = 0, train_n = 0, eval_n = 0, threads = 0;
    std::string dir = "saves";

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "-h") || !std::strcmp(argv[i], "--help")) { usage(); return 0; }
        else if (!std::strcmp(argv[i], "--board") && i + 1 < argc) n = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--bench") && i + 1 < argc) bench_n = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--pure")) pure = true;
        else if (!std::strcmp(argv[i], "--resume")) { resume = true; pure = true; }
        else if (!std::strcmp(argv[i], "--watch")) { watch = true; pure = true; }
        else if (!std::strcmp(argv[i], "--train") && i + 1 < argc) train_n = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--eval") && i + 1 < argc) eval_n = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--save-dir") && i + 1 < argc) dir = argv[++i];
    }

    if (n < 2 || n > 200) {
        std::fprintf(stderr, "board size must be 2..200\n");
        return 1;
    }

    int workers = (threads > 0) ? threads : Trainer::default_threads();
    if (bench_n > 0) { run_bench(n, bench_n, workers); return 0; }

    Trainer trainer(dir);
    if (train_n > 0) {
        if (resume) trainer.load_ckpt();
        trainer.train_headless(train_n, workers);
        return 0;
    }
    if (eval_n > 0) {
        if (!trainer.load_best()) return 1;
        trainer.eval(eval_n, workers);
        return 0;
    }

    std::string msg;
    float msg_t = 0.0f;
    auto notify = [&](const std::string& s) { msg = s; msg_t = 2.6f; };

    Game g(n);
    Solver solver(n);
    HudState hud{};
    hud.active = !pure;
    hud.n_text = std::to_string(n);

    auto run_t0 = std::chrono::steady_clock::now();
    auto rate_t0 = std::chrono::steady_clock::now();
    long long mv_acc = 0;

    auto set_board = [&](int new_n) {
        n = new_n;
        g = Game(new_n);
        solver = Solver(new_n);
        hud.wins = 0;
        hud.played = 0;
        hud.last_steps = 0;
        hud.last_secs = 0.0;
        hud.show_path = false;
        hud.n_text = std::to_string(new_n);
        hud.clear_run();
        run_t0 = std::chrono::steady_clock::now();
        hud.last_move = solver.pick(g, hud.show_path, new_n > 10);
        notify(TextFormat("Board set to %dx%d (%d boxes)", new_n, new_n, new_n * new_n));
    };

    if (hud.active) {
        hud.last_move = solver.pick(g, hud.show_path, n > 10);
    } else if (watch && trainer.load_best()) {
        trainer.stats().watching = true;
    } else if (resume) {
        trainer.load_ckpt();
    }

    InitWindow(View::win_w, View::win_h, "Snake AI");
    SetExitKey(KEY_NULL);
    SetTargetFPS(60);

    View view;
    int spd = (n >= 50) ? 3 : (n >= 20 ? 2 : 1);
    int fast_left = 0;
    int fast_done = 0;
    float timer = 0.0f;
    auto fast_t0 = std::chrono::steady_clock::now();
    bool quit = false;

    while (!WindowShouldClose() && !quit) {
        float dt = GetFrameTime();
        if (msg_t > 0.0f && fast_left == 0) {
            msg_t -= dt;
            if (msg_t <= 0.0f) msg.clear();
        }

        if (hud.active) {
            Rectangle box = view.size_box();
            if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
                if (CheckCollisionPointRec(GetMousePosition(), box)) {
                    hud.editing_n = true;
                    hud.n_text.clear();
                } else {
                    hud.editing_n = false;
                }
            }
            if (!hud.editing_n && IsKeyPressed(KEY_N)) {
                hud.editing_n = true;
                hud.n_text.clear();
            }

            if (hud.editing_n) {
                int ch = GetCharPressed();
                while (ch > 0) {
                    if (ch >= '0' && ch <= '9' && hud.n_text.size() < 3) hud.n_text.push_back(char(ch));
                    ch = GetCharPressed();
                }
                if (IsKeyPressed(KEY_BACKSPACE) && !hud.n_text.empty()) hud.n_text.pop_back();
                if (IsKeyPressed(KEY_ESCAPE)) {
                    hud.editing_n = false;
                    hud.n_text = std::to_string(n);
                }
                if (IsKeyPressed(KEY_ENTER) || IsKeyPressed(KEY_KP_ENTER)) {
                    int val = hud.n_text.empty() ? 0 : std::atoi(hud.n_text.c_str());
                    if (val >= 2 && val <= 200) {
                        set_board(val);
                        spd = (val >= 50) ? 3 : (val >= 20 ? 2 : 1);
                        timer = 0.0f;
                    } else {
                        notify("Size must be between 2 and 200");
                    }
                    hud.editing_n = false;
                    hud.n_text = std::to_string(n);
                }
            }
        }

        int btn = hud.editing_n ? 0 : view.clicked_button();
        if (!hud.editing_n) {
            if (IsKeyPressed(KEY_ESCAPE) || (hud.active && btn == 5)) quit = true;
            if (IsKeyPressed(KEY_SPACE) || btn == 1) {
                spd = (spd + 1) % (hud.active ? 4 : 3);
                notify(spd == 0 ? "Speed: 1x" : spd == 1 ? "Speed: 6x" : spd == 2 ? "Speed: 40x" : "Speed: Max");
            }
            if ((IsKeyPressed(KEY_V) || (hud.active && btn == 2)) && hud.active) {
                hud.show_path = !hud.show_path;
            }
            if (IsKeyPressed(KEY_E) || btn == 3) {
                if (hud.active) {
                    if (n != 10) notify("Neural Net only works on 10x10");
                    else {
                        hud.active = false;
                        spd = std::min(spd, 2);
                        trainer.load_best();
                        trainer.stats().watching = true;
                        trainer.game().reset();
                        notify("Switched to Neural Net");
                    }
                } else {
                    fast_left = 0;
                    hud.active = true;
                    set_board(n);
                }
            }
            if (IsKeyPressed(KEY_R) || (hud.active && btn == 4)) {
                if (hud.active) {
                    g.reset();
                    solver.reset();
                    hud.clear_run();
                    run_t0 = std::chrono::steady_clock::now();
                    hud.last_move = solver.pick(g, hud.show_path, n > 10);
                } else {
                    trainer.game().reset();
                }
                timer = 0.0f;
            }
            if (!hud.active) {
                if (IsKeyPressed(KEY_F) || btn == 2) {
                    if (fast_left > 0) {
                        fast_left = 0;
                        trainer.save_ckpt();
                        trainer.game().reset();
                        notify("Training paused & saved");
                    } else {
                        trainer.stats().watching = false;
                        fast_left = 1000;
                        fast_done = 0;
                        fast_t0 = std::chrono::steady_clock::now();
                    }
                }
                if (IsKeyPressed(KEY_M) || btn == 4) {
                    fast_left = 0;
                    if (!trainer.stats().watching) {
                        trainer.save_ckpt();
                        if (trainer.load_best()) {
                            trainer.stats().watching = true;
                            trainer.game().reset();
                        }
                    } else {
                        trainer.load_ckpt();
                        trainer.stats().watching = false;
                        trainer.game().reset();
                    }
                }
                if (IsKeyPressed(KEY_S) || btn == 5) {
                    trainer.save_ckpt();
                    trainer.save_best();
                    notify("Progress saved");
                }
            }
        }

        if (hud.active) {
            if (spd == 3) {
                auto b0 = std::chrono::steady_clock::now();
                int batch = 0;
                while (true) {
                    SolverMove m = solver.pick(g, false, true);
                    StepInfo r = g.step_dir(m.dir);
                    batch += 1;
                    mv_acc += 1;
                    if (r.ate) hud.on_apple(g);
                    if (r.done) {
                        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - run_t0).count();
                        hud.played += 1;
                        if (r.won) {
                            hud.wins += 1;
                            hud.last_steps = g.steps();
                            hud.last_secs = secs;
                            notify(TextFormat("Won %d/%d in %.2fs", g.score(), g.max_score(), secs));
                        }
                        g.reset();
                        solver.reset();
                        hud.clear_run();
                        run_t0 = std::chrono::steady_clock::now();
                        break;
                    }
                    if ((batch & 255) == 0 &&
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b0).count() >= 11.0) {
                        break;
                    }
                }
                hud.last_move.label = "Max speed";
                hud.last_move.depth = g.cells();
                hud.last_move.path.clear();
            } else {
                float hz = (spd == 0) ? 9.0f : (spd == 1) ? 54.0f : 360.0f;
                float interval = 1.0f / hz;
                int cap = (spd == 0) ? 1 : (spd == 1) ? 2 : 12;

                timer += dt;
                int done_n = 0;
                while (timer >= interval && done_n < cap) {
                    timer -= interval;
                    done_n += 1;
                    hud.last_move = solver.pick(g, hud.show_path && (done_n == cap || spd <= 1), n > 10);
                    StepInfo r = g.step_dir(hud.last_move.dir);
                    mv_acc += 1;
                    if (r.ate) hud.on_apple(g);
                    if (r.done) {
                        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - run_t0).count();
                        hud.played += 1;
                        if (r.won) {
                            hud.wins += 1;
                            hud.last_steps = g.steps();
                            hud.last_secs = secs;
                            notify(TextFormat("Won %d/%d in %.2fs", g.score(), g.max_score(), secs));
                        }
                        g.reset();
                        solver.reset();
                        hud.clear_run();
                        run_t0 = std::chrono::steady_clock::now();
                        hud.last_move = solver.pick(g, hud.show_path, n > 10);
                        break;
                    }
                }
            }

            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - rate_t0).count();
            if (el >= 0.25) {
                hud.rate = double(mv_acc) / el;
                mv_acc = 0;
                rate_t0 = std::chrono::steady_clock::now();
            }
            view.tick(dt);
            view.render(g, trainer.stats(), 0.0f, spd, false, hud, msg.c_str());
        } else {
            bool training_fast = (fast_left > 0);
            float hz = (spd == 0) ? 9.0f : (spd == 1) ? 54.0f : 360.0f;
            float interval = 1.0f / hz;

            if (training_fast) {
                int burst = std::min(fast_left, workers * 8);
                trainer.train_headless(burst, workers, true);
                fast_left -= burst;
                fast_done += burst;
                double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - fast_t0).count();
                double gps = (secs > 0.01) ? double(fast_done) / secs : 0.0;
                if (fast_left == 0) {
                    trainer.save_ckpt();
                    notify(TextFormat("Done +1000 in %.1fs (%.0f games/s)", secs, gps));
                    training_fast = false;
                } else {
                    msg = TextFormat("Training: %d left (%.0f games/s)", fast_left, gps);
                }
            } else {
                bool train = !trainer.stats().watching;
                timer += dt;
                int cap = (spd == 2) ? 12 : 4;
                int done_n = 0;
                while (timer >= interval && done_n < cap) {
                    timer -= interval;
                    done_n += 1;
                    StepInfo r = trainer.step(train);
                    if (r.done) trainer.game().reset();
                }
            }

            view.tick(dt);
            view.render(trainer.game(), trainer.stats(), trainer.agent().eps(), spd, training_fast, hud, msg.c_str());
        }
    }

    if (!hud.active && !trainer.stats().watching && trainer.stats().games > 0) {
        trainer.save_ckpt();
    }

    view.close();
    CloseWindow();
    return 0;
}
