#include "solver.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>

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

struct HamDfs {
    int tail = 0;
    u128 tail_bit = 0;
    int nodes = 0;
    int limit = 2500;
    std::array<int, bb_cells> path{};
    int len = 0;

    bool feasible(int cur, u128 rem) const {
        int cnt = pop128(rem);
        if (cnt == 0) return (expand10(u128(1) << cur) & tail_bit) != 0;

        u128 cbit = u128(1) << cur;
        u128 entry = expand10(cbit) & rem;
        if (entry == 0) return false;
        if ((expand10(tail_bit) & rem) == 0) return false;

        int ev = pop128(rem & even_mask);
        int od = cnt - ev;
        bool cur_ev = ((cur % bb_n + cur / bb_n) & 1) == 0;
        bool tail_ev = ((tail % bb_n + tail / bb_n) & 1) == 0;
        if (cur_ev == tail_ev) {
            if ((cnt & 1) == 0) return false;
            if (cur_ev && od != ev + 1) return false;
            if (!cur_ev && ev != od + 1) return false;
        } else {
            if ((cnt & 1) != 0) return false;
            if (ev != od) return false;
        }

        u128 seen = entry;
        u128 front = entry;
        while (front) {
            front = expand10(front) & rem & ~seen;
            seen |= front;
        }
        if (seen != rem) return false;

        u128 cadj = expand10(cbit) & rem;
        u128 tadj = expand10(tail_bit) & rem;
        u128 tmp = rem;
        while (tmp) {
            u128 one = tmp & (~tmp + 1);
            tmp ^= one;
            int deg = pop128(expand10(one) & rem);
            int ext = ((one & cadj) ? 1 : 0) + ((one & tadj) ? 1 : 0);
            if (deg + ext < 2) return false;
        }
        return true;
    }

    bool run(int cur, u128 rem) {
        if (++nodes > limit) return false;
        if (rem == 0) return (expand10(u128(1) << cur) & tail_bit) != 0;
        if (!feasible(cur, rem)) return false;

        int cx = cur % bb_n;
        int cy = cur / bb_n;
        constexpr int dx[4] = {1, -1, 0, 0};
        constexpr int dy[4] = {0, 0, 1, -1};

        struct Cand { int id; int score; };
        Cand cands[4];
        int n = 0;

        for (int k = 0; k < 4; ++k) {
            int nx = cx + dx[k];
            int ny = cy + dy[k];
            if (nx < 0 || nx >= bb_n || ny < 0 || ny >= bb_n) continue;
            int nid = ny * bb_n + nx;
            u128 nbit = u128(1) << nid;
            if ((rem & nbit) == 0) continue;

            u128 nrem = rem & ~nbit;
            int exits = pop128(expand10(nbit) & nrem);
            int wall = (nx == 0 || nx == bb_n - 1 || ny == 0 || ny == bb_n - 1) ? -1 : 0;
            int near_t = ((expand10(nbit) & tail_bit) != 0) ? 3 : 0;
            cands[n++] = {nid, exits * 8 + near_t + wall};
        }

        for (int i = 1; i < n; ++i) {
            Cand key = cands[i];
            int j = i - 1;
            while (j >= 0 && cands[j].score > key.score) { cands[j + 1] = cands[j]; --j; }
            cands[j + 1] = key;
        }

        for (int i = 0; i < n; ++i) {
            int nid = cands[i].id;
            path[len++] = nid;
            if (run(nid, rem & ~(u128(1) << nid))) return true;
            len -= 1;
            if (nodes > limit) return false;
        }
        return false;
    }
};
}

Solver::Solver(int n)
    : n_(std::max(2, n)),
      cells_(n_ * n_),
      cycle_len_((n_ % 2 == 0) ? cells_ : (cells_ - 1)),
      odd_((n_ % 2) != 0),
      next_(cells_, -1),
      rank_(cells_, -1),
      parent_(cells_, -1),
      queue_(cells_, 0),
      tmp_next_(cells_, -1),
      seen_(cells_, 0) {
    build_cycle();
}

void Solver::reset() {
    build_cycle();
}

void Solver::build_cycle() {
    std::fill(next_.begin(), next_.end(), -1);
    std::fill(rank_.begin(), rank_.end(), -1);

    std::vector<int> order;
    order.reserve(cycle_len_);

    if (!odd_) {
        for (int x = 0; x < n_; ++x) order.push_back(x);
        for (int y = 1; y < n_; ++y) {
            if (y % 2 == 1) {
                for (int x = n_ - 1; x >= 1; --x) order.push_back(y * n_ + x);
            } else {
                for (int x = 1; x < n_; ++x) order.push_back(y * n_ + x);
            }
        }
        for (int y = n_ - 1; y >= 1; --y) order.push_back(y * n_);
        odd_p_ = odd_q_ = odd_active_ = odd_skip_ = -1;
    } else {
        for (int x = 0; x < n_; ++x) order.push_back(x);
        for (int y = 1; y <= n_ - 3; ++y) {
            if (y % 2 == 1) {
                for (int x = n_ - 1; x >= 1; --x) order.push_back(y * n_ + x);
            } else {
                for (int x = 1; x < n_; ++x) order.push_back(y * n_ + x);
            }
        }
        order.push_back((n_ - 2) * n_ + (n_ - 1));
        for (int x = n_ - 2; x >= 1; --x) {
            if ((x % 2) == 1) {
                order.push_back((n_ - 2) * n_ + x);
                order.push_back((n_ - 1) * n_ + x);
            } else {
                order.push_back((n_ - 1) * n_ + x);
                order.push_back((n_ - 2) * n_ + x);
            }
        }
        for (int y = n_ - 1; y >= 1; --y) order.push_back(y * n_);

        odd_p_ = (n_ - 2) * n_ + (n_ - 1);
        odd_active_ = (n_ - 2) * n_ + (n_ - 2);
        odd_q_ = (n_ - 1) * n_ + (n_ - 2);
        odd_skip_ = (n_ - 1) * n_ + (n_ - 1);
    }

    for (int i = 0; i < static_cast<int>(order.size()); ++i) {
        next_[order[i]] = order[(i + 1) % order.size()];
        rank_[order[i]] = i;
    }
}

void Solver::rebuild_pos() {
    std::fill(rank_.begin(), rank_.end(), -1);
    int cur = 0;
    for (int i = 0; i < cycle_len_; ++i) {
        rank_[cur] = i;
        cur = next_[cur];
    }
}

int Solver::fwd_dist(int a, int b) const {
    int pa = rank_[a];
    int pb = rank_[b];
    if (pa < 0 || pb < 0) return cycle_len_;
    int d = pb - pa;
    return (d >= 0) ? d : (d + cycle_len_);
}

void Solver::maybe_flip_corner(const Game& g) {
    if (!odd_) return;
    int hid = g.id(g.body().front());
    int fid = g.id(g.food());
    if (hid == odd_p_ && fid == odd_skip_ && !g.is_occupied(g.pos(odd_active_))) {
        int r = rank_[odd_active_];
        next_[odd_p_] = odd_skip_;
        next_[odd_skip_] = odd_q_;
        next_[odd_active_] = -1;
        rank_[odd_skip_] = r;
        rank_[odd_active_] = -1;
        std::swap(odd_active_, odd_skip_);
    }
}

bool Solver::check_cycle(const Game& g) const {
    std::vector<uint8_t> vis(cells_, 0);
    int cur = 0;
    for (int i = 0; i < cycle_len_; ++i) {
        if (cur < 0 || cur >= cells_ || vis[cur]) return false;
        vis[cur] = 1;
        int nxt = next_[cur];
        if (nxt < 0 || nxt >= cells_) return false;
        Pos a = g.pos(cur);
        Pos b = g.pos(nxt);
        if (std::abs(a.x - b.x) + std::abs(a.y - b.y) != 1) return false;
        cur = nxt;
    }
    if (cur != 0) return false;

    const auto& s = g.body();
    if (s.size() < 2) return true;
    int tid = g.id(s.back());
    if (rank_[tid] < 0) return false;
    int prev = 0;
    for (size_t i = s.size() - 1; i-- > 0;) {
        int cid = g.id(s[i]);
        if (rank_[cid] < 0) return false;
        int d = fwd_dist(tid, cid);
        if (d <= prev) return false;
        prev = d;
    }
    return true;
}

bool Solver::is_safe(const Game& g, Pos nh, bool eating) const {
    if (g.is_danger(nh)) return false;
    int nid = g.id(nh);
    if (rank_[nid] < 0) return false;

    const auto& s = g.body();
    int hid = g.id(s.front());
    int tid = g.id(s.back());
    int dn = fwd_dist(hid, nid);
    int dt = fwd_dist(hid, tid);

    if (dn == 1) return true;
    if (dn == 0) return false;
    if (static_cast<int>(s.size()) >= cycle_len_ - 3) return false;
    if (dn >= dt) return false;
    if (eating && (dt - dn < 2)) return false;
    return true;
}

std::vector<Pos> Solver::bfs_food(const Game& g, int& nodes) {
    stamp_ += 1;
    if (stamp_ == 0) {
        std::fill(seen_.begin(), seen_.end(), 0);
        stamp_ = 1;
    }

    int hid = g.id(g.body().front());
    int fid = g.id(g.food());
    int tid = g.id(g.body().back());
    const auto& occ = g.grid();

    seen_[hid] = stamp_;
    parent_[hid] = hid;
    int qh = 0, qt = 0;
    queue_[qt++] = hid;

    constexpr int dx[4] = {1, -1, 0, 0};
    constexpr int dy[4] = {0, 0, 1, -1};

    bool found = false;
    while (qh < qt) {
        int cur = queue_[qh++];
        nodes += 1;
        if (cur == fid) { found = true; break; }
        int cx = cur % n_;
        int cy = cur / n_;
        for (int k = 0; k < 4; ++k) {
            int nx = cx + dx[k];
            int ny = cy + dy[k];
            if (nx < 0 || nx >= n_ || ny < 0 || ny >= n_) continue;
            int nid = ny * n_ + nx;
            if (seen_[nid] == stamp_) continue;
            if (occ[nid] && !(nid == tid && nid != fid)) continue;
            seen_[nid] = stamp_;
            parent_[nid] = cur;
            queue_[qt++] = nid;
        }
    }

    if (!found) return {};
    std::vector<Pos> path;
    int cur = fid;
    while (cur != hid) {
        path.push_back(g.pos(cur));
        cur = parent_[cur];
    }
    std::reverse(path.begin(), path.end());
    return path;
}

bool Solver::repair_cycle10(const Game& g, Dir cand, int cur_dist, int& nodes, std::vector<int>& out) {
    if (n_ != bb_n) return false;
    const auto& s = g.body();
    Pos nh = g.next_pos(s.front(), cand);
    if (g.is_danger(nh)) return false;

    bool eating = (nh == g.food());
    int next_len = eating ? static_cast<int>(s.size()) + 1 : static_cast<int>(s.size());
    if (next_len >= bb_cells) return false;

    int fid = g.id(g.food());
    int nhid = g.id(nh);
    int man = std::abs(nh.x - g.food().x) + std::abs(nh.y - g.food().y);
    if (!eating && man >= cur_dist) return false;

    u128 body = g.body_mask();
    if (!eating) body &= ~(u128(1) << g.id(s.back()));
    body |= (u128(1) << nhid);

    int new_tail = eating ? g.id(s.back()) : g.id(s[s.size() - 2]);
    u128 rem = full_mask & ~body;

    HamDfs dfs{};
    dfs.tail = new_tail;
    dfs.tail_bit = u128(1) << new_tail;
    dfs.limit = node_lim_;

    bool ok = dfs.run(nhid, rem);
    nodes += dfs.nodes;
    if (!ok) return false;

    out.assign(bb_cells, -1);
    int end = eating ? static_cast<int>(s.size()) : static_cast<int>(s.size()) - 1;
    for (int i = end - 1; i >= 1; --i) {
        out[g.id(s[i])] = g.id(s[i - 1]);
    }
    out[g.id(s[0])] = nhid;

    if (dfs.len == 0) {
        out[nhid] = new_tail;
    } else {
        out[nhid] = dfs.path[0];
        for (int i = 0; i + 1 < dfs.len; ++i) out[dfs.path[i]] = dfs.path[i + 1];
        out[dfs.path[dfs.len - 1]] = new_tail;
    }

    if (!eating) {
        int nd = 0;
        int cur = nhid;
        while (cur != fid && nd < bb_cells) {
            cur = out[cur];
            nd += 1;
        }
        if (nd >= cur_dist) return false;
    }

    return true;
}

Dir Solver::naive_move(const Game& g) const {
    const_cast<Solver*>(this)->maybe_flip_corner(g);
    int hid = g.id(g.body().front());
    if (odd_ && static_cast<int>(g.body().size()) == cells_ - 1 &&
        std::abs(g.body().front().x - g.food().x) +
        std::abs(g.body().front().y - g.food().y) == 1 &&
        !g.is_danger(g.food())) {
        return dir_between(g.body().front(), g.food());
    }
    return dir_between(g.body().front(), g.pos(next_[hid]));
}

SolverMove Solver::pick(const Game& g, bool want_path, bool fast) {
    auto t0 = std::chrono::steady_clock::now();
    SolverMove res{};

    maybe_flip_corner(g);

    const auto& s = g.body();
    Pos head = s.front();
    Pos tail = s.back();
    Pos food = g.food();

    int hid = g.id(head);
    int tid = g.id(tail);
    int fid = g.id(food);
    int dt = fwd_dist(hid, tid);
    bool off_cycle = (rank_[fid] < 0);
    int df = off_cycle ? (fwd_dist(hid, odd_p_) + 1) : fwd_dist(hid, fid);

    if (static_cast<int>(s.size()) == cells_ - 1 &&
        !g.is_danger(food) &&
        std::abs(head.x - food.x) + std::abs(head.y - food.y) == 1) {
        res.dir = dir_between(head, food);
        res.nodes = 1;
        res.depth = 1;
        res.label = "Final move";
        if (want_path) res.path = {food};
        res.micros = fast ? 0.0 :
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }

    if (!off_cycle && df == 1 && next_[hid] == fid) {
        res.dir = dir_between(head, food);
        res.nodes = 1;
        res.depth = 1;
        if (!fast) res.label = "Next box";
        if (want_path) res.path = {food};
        return res;
    }

    float full = float(s.size()) / float(cells_);
    bool shortcuts = (full < 0.42f);

    Dir chosen = dir_between(head, g.pos(next_[hid]));
    bool jumped = false;
    int picked = -1;

    if (n_ != bb_n || fast) {
        if (shortcuts && !off_cycle && df < dt) {
            Dir all[4] = {Dir::Up, Dir::Down, Dir::Left, Dir::Right};
            int best_j = -1;
            for (Dir d : all) {
                if ((g.dir() == Dir::Up && d == Dir::Down) ||
                    (g.dir() == Dir::Down && d == Dir::Up) ||
                    (g.dir() == Dir::Left && d == Dir::Right) ||
                    (g.dir() == Dir::Right && d == Dir::Left)) {
                    continue;
                }
                Pos np = g.next_pos(head, d);
                if (!is_safe(g, np, np == food)) continue;
                int dn = fwd_dist(hid, g.id(np));
                if (dn > df) continue;
                if (dn > best_j) {
                    best_j = dn;
                    chosen = d;
                    jumped = (dn > 1);
                }
                res.nodes += 1;
            }
        }
        res.dir = chosen;
        res.shortcut = jumped;
        if (want_path) {
            Pos first = g.next_pos(head, chosen);
            res.path.push_back(first);
            if (first != food) {
                int cur = g.id(first);
                int cap = std::min(160, cycle_len_);
                for (int k = 1; cur != fid && k < cap && cur >= 0; ++k) {
                    cur = next_[cur];
                    if (cur < 0) break;
                    res.path.push_back(g.pos(cur));
                }
            }
            res.depth = static_cast<int>(res.path.size());
        } else {
            res.depth = df;
        }
        if (!fast) {
            res.label = jumped ? "Shortcut" : "Safe loop";
            res.micros = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - t0).count();
        }
        return res;
    }

    std::vector<Pos> food_path;
    if (want_path || shortcuts) {
        food_path = bfs_food(g, res.nodes);
    }

    if (shortcuts && !food_path.empty()) {
        Pos first = food_path[0];
        Dir bdir = dir_between(head, first);
        int dn = fwd_dist(hid, g.id(first));
        bool eat = (first == food);
        if (is_safe(g, first, eat) && !(df < dt && dn > df) && (df < dt || eat)) {
            chosen = bdir;
            jumped = (dn > 1);
            picked = 1;
        }
    }

    if (picked == -1 && shortcuts) {
        int man_now = std::abs(head.x - food.x) + std::abs(head.y - food.y);
        if (df > man_now + 1) {
            Dir all[4] = {Dir::Up, Dir::Down, Dir::Left, Dir::Right};
            struct Cand { Dir d; int dist; };
            Cand cands[4];
            int cnt = 0;
            for (Dir d : all) {
                if ((g.dir() == Dir::Up && d == Dir::Down) ||
                    (g.dir() == Dir::Down && d == Dir::Up) ||
                    (g.dir() == Dir::Left && d == Dir::Right) ||
                    (g.dir() == Dir::Right && d == Dir::Left)) {
                    continue;
                }
                Pos np = g.next_pos(head, d);
                if (g.is_danger(np)) continue;
                int md = std::abs(np.x - food.x) + std::abs(np.y - food.y);
                if (!food_path.empty() && np == food_path[0]) md -= 100;
                cands[cnt++] = {d, md};
            }
            for (int i = 1; i < cnt; ++i) {
                Cand key = cands[i];
                int j = i - 1;
                while (j >= 0 && cands[j].dist > key.dist) { cands[j + 1] = cands[j]; --j; }
                cands[j + 1] = key;
            }
            for (int i = 0; i < cnt; ++i) {
                Pos np = g.next_pos(head, cands[i].d);
                if (np == food || std::abs(np.x - food.x) + std::abs(np.y - food.y) < df) {
                    if (repair_cycle10(g, cands[i].d, df, res.nodes, tmp_next_)) {
                        next_ = tmp_next_;
                        rebuild_pos();
                        chosen = cands[i].d;
                        res.replanned = true;
                        jumped = true;
                        picked = 2;
                        break;
                    }
                }
            }
        }
    }

    if (picked == -1 && shortcuts && df < dt) {
        Dir all[4] = {Dir::Up, Dir::Down, Dir::Left, Dir::Right};
        int best_j = -1;
        for (Dir d : all) {
            if ((g.dir() == Dir::Up && d == Dir::Down) ||
                (g.dir() == Dir::Down && d == Dir::Up) ||
                (g.dir() == Dir::Left && d == Dir::Right) ||
                (g.dir() == Dir::Right && d == Dir::Left)) {
                continue;
            }
            Pos np = g.next_pos(head, d);
            if (!is_safe(g, np, np == food)) continue;
            int dn = fwd_dist(hid, g.id(np));
            if (dn > df) continue;
            if (dn > best_j) {
                best_j = dn;
                chosen = d;
                jumped = (dn > 1);
            }
            res.nodes += 1;
        }
    }

    res.dir = chosen;
    res.shortcut = jumped;

    if (want_path) {
        Pos first = g.next_pos(head, chosen);
        res.path.push_back(first);
        if (first != food) {
            int cur = g.id(first);
            int cap = std::min(cycle_len_, 120);
            for (int k = 1; cur != fid && k < cap && cur >= 0; ++k) {
                cur = next_[cur];
                if (cur < 0) break;
                res.path.push_back(g.pos(cur));
            }
        }
        res.depth = static_cast<int>(res.path.size());
    } else {
        res.depth = food_path.empty() ? df : static_cast<int>(food_path.size());
    }

    if (res.replanned) res.label = "New path found";
    else if (jumped) res.label = "Shortcut";
    else res.label = "Safe loop";

    res.micros = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - t0).count();
    return res;
}
