#include "net.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>

Net::Net() {
    std::mt19937 gen(std::random_device{}());
    std::normal_distribution<float> d1(0.0f, std::sqrt(2.0f / float(in_size)));
    std::normal_distribution<float> d2(0.0f, std::sqrt(2.0f / float(hidden)));

    for (int h = 0; h < hidden; ++h) {
        b1[h] = 0.0f;
        w2[h] = d2(gen);
        for (int i = 0; i < in_size; ++i) w1[h][i] = d1(gen);
    }
    b2 = 0.0f;
}

void Net::zero() {
    for (int h = 0; h < hidden; ++h) {
        w1[h].fill(0.0f);
        b1[h] = 0.0f;
        w2[h] = 0.0f;
    }
    b2 = 0.0f;
}

float Net::eval(const Features& f) const {
    float out = b2;
    for (int h = 0; h < hidden; ++h) {
        float s = b1[h];
        const auto& row = w1[h];
        for (int i = 0; i < in_size; ++i) s += row[i] * f[i];
        if (s > 0.0f) out += w2[h] * s;
    }
    return out;
}

float Net::eval_cached(const Features& f, std::array<float, hidden>& h_out) const {
    float out = b2;
    for (int h = 0; h < hidden; ++h) {
        float s = b1[h];
        const auto& row = w1[h];
        for (int i = 0; i < in_size; ++i) s += row[i] * f[i];
        float a = (s > 0.0f) ? s : 0.0f;
        h_out[h] = a;
        out += w2[h] * a;
    }
    return out;
}

void Net::save(std::ostream& os) const {
    os << std::setprecision(8);
    for (int h = 0; h < hidden; ++h) {
        for (int i = 0; i < in_size; ++i) os << w1[h][i] << ' ';
        os << b1[h] << ' ' << w2[h] << '\n';
    }
    os << b2 << '\n';
}

bool Net::load(std::istream& is) {
    for (int h = 0; h < hidden; ++h) {
        for (int i = 0; i < in_size; ++i) {
            if (!(is >> w1[h][i])) return false;
        }
        if (!(is >> b1[h] >> w2[h])) return false;
    }
    return static_cast<bool>(is >> b2);
}

Agent::Agent() : target_(policy_), rng_(std::random_device{}()) {
    m_.zero();
    v_.zero();
    mem_.reserve(mem_cap);
}

int Agent::act(const ActionObs& obs, bool explore, bool& random_pick) {
    if (explore) {
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        if (u(rng_) < eps_) {
            random_pick = true;
            std::uniform_int_distribution<int> ad(0, Game::action_count - 1);
            return ad(rng_);
        }
    }
    random_pick = false;
    float q0 = policy_.eval(obs[0]);
    float q1 = policy_.eval(obs[1]);
    float q2 = policy_.eval(obs[2]);
    int best = 0;
    float bq = q0;
    if (q1 > bq) { best = 1; bq = q1; }
    if (q2 > bq) best = 2;
    return best;
}

void Agent::store(const ActionObs& obs, int act, float reward, const ActionObs& next_obs, bool done) {
    Sample s{obs, act, reward, next_obs, done};
    if (mem_.size() < mem_cap) {
        mem_.push_back(s);
    } else {
        mem_[pos_] = s;
        pos_ = (pos_ + 1) % mem_cap;
    }
    seen_ += 1;
}

float Agent::maybe_train() {
    if (mem_.size() < batch_size || (seen_ % train_every) != 0) return 0.0f;
    return train_batch();
}

float Agent::train_batch() {
    if (mem_.size() < batch_size) return 0.0f;

    Net grad{};
    grad.zero();

    std::uniform_int_distribution<size_t> dist(0, mem_.size() - 1);
    float loss = 0.0f;
    constexpr float inv_b = 1.0f / float(batch_size);

    std::array<float, Net::hidden> h{};
    for (size_t b = 0; b < batch_size; ++b) {
        const Sample& sp = mem_[dist(rng_)];
        const Features& chosen = sp.obs[sp.act];

        float pred = policy_.eval_cached(chosen, h);
        float tgt = sp.reward;
        if (!sp.done) {
            float p0 = policy_.eval(sp.next_obs[0]);
            float p1 = policy_.eval(sp.next_obs[1]);
            float p2 = policy_.eval(sp.next_obs[2]);
            int best = 0;
            float bp = p0;
            if (p1 > bp) { best = 1; bp = p1; }
            if (p2 > bp) best = 2;
            tgt += gamma * target_.eval(sp.next_obs[best]);
        }

        float diff = pred - tgt;
        loss += diff * diff;
        float dout = std::clamp(2.0f * diff * inv_b, -1.0f, 1.0f);

        grad.b2 += dout;
        for (int i = 0; i < Net::hidden; ++i) {
            if (h[i] > 0.0f) {
                grad.w2[i] += dout * h[i];
                float dh = dout * policy_.w2[i];
                grad.b1[i] += dh;
                auto& row = grad.w1[i];
                for (int j = 0; j < Net::in_size; ++j) {
                    row[j] += dh * chosen[j];
                }
            }
        }
    }

    constexpr float b1 = 0.9f;
    constexpr float b2 = 0.999f;
    constexpr float eps = 1e-8f;
    b1_pow_ *= b1;
    b2_pow_ *= b2;
    if (b1_pow_ < 1e-30f) b1_pow_ = 0.0f;
    if (b2_pow_ < 1e-30f) b2_pow_ = 0.0f;
    const float inv1 = 1.0f / (1.0f - b1_pow_);
    const float inv2 = 1.0f / (1.0f - b2_pow_);

    auto step_w = [&](float& w, float& m, float& v, float g) {
        m = b1 * m + (1.0f - b1) * g;
        v = b2 * v + (1.0f - b2) * g * g;
        w -= lr * (m * inv1) / (std::sqrt(v * inv2) + eps);
    };

    step_w(policy_.b2, m_.b2, v_.b2, grad.b2);
    for (int i = 0; i < Net::hidden; ++i) {
        step_w(policy_.b1[i], m_.b1[i], v_.b1[i], grad.b1[i]);
        step_w(policy_.w2[i], m_.w2[i], v_.w2[i], grad.w2[i]);
        for (int j = 0; j < Net::in_size; ++j) {
            step_w(policy_.w1[i][j], m_.w1[i][j], v_.w1[i][j], grad.w1[i][j]);
        }
    }

    updates_ += 1;
    if (updates_ % sync_every == 0) target_ = policy_;

    return loss * inv_b;
}

void Agent::decay_eps() {
    eps_ = std::max(eps_end, eps_ * eps_decay);
}

bool Agent::save_model(const std::string& path) const {
    std::ofstream os(path);
    if (!os) return false;
    os << "SNAKE_ACTION_DQN_V4 " << Net::in_size << ' ' << Net::hidden << '\n';
    policy_.save(os);
    return os.good();
}

bool Agent::load_model(const std::string& path) {
    std::ifstream is(path);
    if (!is) return false;
    std::string tag;
    int in_s = 0, hid_s = 0;
    if (!(is >> tag >> in_s >> hid_s)) return false;
    if (tag != "SNAKE_ACTION_DQN_V4" || in_s != Net::in_size || hid_s != Net::hidden) return false;
    if (!policy_.load(is)) return false;
    target_ = policy_;
    return true;
}

void Agent::write_ckpt(std::ostream& os) const {
    os << "SNAKE_ACTION_CKPT_V4 " << Net::in_size << ' ' << Net::hidden << '\n';
    os << std::setprecision(8) << eps_ << ' ' << updates_ << ' ' << b1_pow_ << ' ' << b2_pow_ << '\n';
    policy_.save(os);
    target_.save(os);
    m_.save(os);
    v_.save(os);
}

bool Agent::read_ckpt(std::istream& is) {
    std::string tag;
    int in_s = 0, hid_s = 0;
    if (!(is >> tag >> in_s >> hid_s)) return false;
    if (tag != "SNAKE_ACTION_CKPT_V4" || in_s != Net::in_size || hid_s != Net::hidden) return false;
    if (!(is >> eps_ >> updates_ >> b1_pow_ >> b2_pow_)) return false;
    if (!policy_.load(is)) return false;
    if (!target_.load(is)) return false;
    if (!m_.load(is)) return false;
    if (!v_.load(is)) return false;
    return true;
}
