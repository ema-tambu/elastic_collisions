// Random-shot stress test for the interactive game.
// Fires many random kicks on the game_4 layout and checks, by sampling the
// exact analytic trajectories *between* events, that disks never overlap or
// leave the table, that energy never increases, and that every shot ends.
//
//   g++ -O2 -std=c++20 -Iinclude -Iexternal tests/stress_test.cpp -o stress && ./stress [shots] [seed] [packed|football]

#include "table.h"
#include <random>
#include <cstdio>
#include <algorithm>

int main(int argc, char** argv) {
    int shots = argc > 1 ? std::atoi(argv[1]) : 300;
    unsigned seed = argc > 2 ? std::atoi(argv[2]) : 1;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);

    Table<double> t(10.0, 5.0, 10.0, 1e-12);
    t.verbose = false; t.collision_engine.verbose = false; t.keep_history = true;
    t.max_events = 200000;
    struct P { double x, y, r, m; };
    std::vector<P> layout = {{0,0.01,0.15,0.5},{-2,0,0.2,1},{-2,1.5,0.2,1},{-2,-1.5,0.2,1},
                             {2,0.22,0.2,1},{2,-0.22,0.2,1},{4,0,0.2,1}};
    if (argc > 3 && std::string(argv[3]) == "packed") {
        // Adversarial layout: everything starts in contact (touching triangle
        // rack, a Newton's cradle line, and a disk resting against a wall).
        layout.clear();
        layout.push_back({-3, 0, 0.2, 1});
        const double r = 0.2, dx = std::sqrt(3.0) * r;
        for (int row = 0; row < 4; ++row)
            for (int k = 0; k <= row; ++k)
                layout.push_back({1.0 + row * dx, (k - row / 2.0) * 2 * r, r, 1});
        for (int k = 0; k < 4; ++k) layout.push_back({-2.0 + k * 0.4, -2.0, 0.2, 1});
        layout.push_back({-4.8, 1.5, 0.2, 1});
    }
    const bool football = argc > 3 && std::string(argv[3]) == "football";
    if (football) {
        // Same pitch as web/game.js: 10 x 6 field, goal mouths of 1.5 m with a
        // 0.5 m deep net, posts at the mouth corners. 5 disks per team + ball.
        const double X = 5, Y = 3, G = 0.75, D = 0.5, R = 0.06;
        t.walls.clear();
        t.add_wall_segment(-X, Y, X, Y);   t.add_wall_segment(-X, -Y, X, -Y);
        for (double sx : {-1.0, 1.0}) {
            t.add_wall_segment(sx*X, G, sx*X, Y);   t.add_wall_segment(sx*X, -Y, sx*X, -G);
            t.add_wall_segment(sx*X, G, sx*(X+D), G);
            t.add_wall_segment(sx*(X+D), G, sx*(X+D), -G);
            t.add_wall_segment(sx*(X+D), -G, sx*X, -G);
            t.add_post(sx*X, G, R); t.add_post(sx*X, -G, R);
        }
        layout = {{0, 0, 0.15, 0.5}};
        for (double sx : {-1.0, 1.0})
            for (auto [x, y] : std::vector<std::pair<double,double>>{{4.4,0},{3.0,1.3},{3.0,-1.3},{1.5,0.7},{1.5,-0.7}})
                layout.push_back({sx*x, y, 0.2, 1});
    }
    for (size_t i = 0; i < layout.size(); ++i)
        t.add_disk({(int)i, layout[i].r, layout[i].m, {layout[i].x, layout[i].y}, {0, 0}});

    const double a = t.collision_engine.mu * t.collision_engine.g;
    const int N = t.disks.size(), stride = 1 + 4 * N;
    int failures = 0, ball_in_net = 0, post_hits = 0; size_t total_events = 0, max_ev = 0;
    double worst_overlap = 0, worst_wall = 0;

    for (int s = 0; s < shots; ++s) {
        t.history.clear();
        int idx = rng() % N;
        double power = 0.05 + 0.95 * U(rng), angle = 360 * U(rng);
        t.kick_disk(idx, power, angle);
        const auto& h = t.history;
        size_t ne = h.size() / stride;
        total_events += ne; max_ev = std::max(max_ev, ne);
        if (!t.stationary_status()) { printf("shot %d did not terminate\n", s); failures++; }
        if (football) {
            bool in_net = false;
            for (size_t e = 0; e < ne; ++e) {
                const double* r = &h[e * stride];
                if (std::abs(r[1]) > 5.0 + 0.15) in_net = true;            // ball wholly over a goal line
                for (int i = 0; i < N; ++i) for (const auto& p : t.posts)
                    if (std::hypot(r[1+4*i] - p.center[0], r[2+4*i] - p.center[1]) < t.disks[i].radius + p.radius + 1e-9) post_hits++;
            }
            ball_in_net += in_net;
        }

        double prevE = 1e300;
        for (size_t e = 0; e + 1 < ne; ++e) {
            const double* r0 = &h[e * stride];
            double t0 = r0[0], dt = h[(e + 1) * stride] - t0;
            double E = 0;
            for (int i = 0; i < N; ++i) E += 0.5 * t.disks[i].mass * (r0[3+4*i]*r0[3+4*i] + r0[4+4*i]*r0[4+4*i]);
            if (E > prevE * (1 + 1e-9) + 1e-12) { printf("shot %d: energy increased at event %zu\n", s, e); failures++; }
            prevE = E;
            for (int k = 0; k <= 16; ++k) {
                double tau = dt * k / 16.0;
                std::vector<std::array<double,2>> pos(N);
                for (int i = 0; i < N; ++i) {
                    double x = r0[1+4*i], y = r0[2+4*i], vx = r0[3+4*i], vy = r0[4+4*i];
                    double v = std::hypot(vx, vy), d = 0;
                    if (v > 0) { double ts = std::min(tau, v / a); d = v * ts - 0.5 * a * ts * ts; x += d * vx / v; y += d * vy / v; }
                    pos[i] = {x, y};
                    double r = t.disks[i].radius;
                    double out = 0;
                    for (const auto& w : t.walls) {
                        if (w.bounded) {   // penetration into a wall segment
                            double ex = w.p1[0]-w.p0[0], ey = w.p1[1]-w.p0[1];
                            double q = std::clamp(((x-w.p0[0])*ex + (y-w.p0[1])*ey) / (ex*ex+ey*ey), 0.0, 1.0);
                            out = std::max(out, r - std::hypot(x - w.p0[0] - q*ex, y - w.p0[1] - q*ey));
                        } else {           // infinite side: must stay on the table side
                            out = std::max({out, std::abs(x) + r - t.width/2, std::abs(y) + r - t.height/2});
                        }
                    }
                    for (const auto& p : t.posts)
                        out = std::max(out, r + p.radius - std::hypot(x - p.center[0], y - p.center[1]));
                    if (out > 1e-6 && worst_wall <= 1e-6)
                        printf("first wall/post penetration: shot %d (disk %d, power %.6f, angle %.6f) event %zu disk %d depth %.3g at (%.6f, %.6f)\n",
                               s, idx, power, angle, e, i, out, x, y);
                    worst_wall = std::max(worst_wall, out);
                }
                for (int i = 0; i < N; ++i) for (int j = i + 1; j < N; ++j) {
                    double ov = t.disks[i].radius + t.disks[j].radius - std::hypot(pos[i][0]-pos[j][0], pos[i][1]-pos[j][1]);
                    if (ov > 1e-6 && worst_overlap <= 1e-6) {
                        printf("first overlap: shot %d (disk %d, power %.6f, angle %.6f) event %zu/%zu tau=%.6g/%.6g disks %d,%d overlap %.3g\n",
                               s, idx, power, angle, e, ne, tau, dt, i, j, ov);
                        for (int q : {i, j}) printf("  disk %d at event: x=%.9f y=%.9f vx=%.9f vy=%.9f\n", q, r0[1+4*q], r0[2+4*q], r0[3+4*q], r0[4+4*q]);
                    }
                    worst_overlap = std::max(worst_overlap, ov);
                }
            }
        }
    }
    if (football) printf("goals=%d post_contacts=%d\n", ball_in_net, post_hits);
    printf("shots=%d events=%zu (max %zu/shot) worst_overlap=%.3g worst_wall=%.3g failures=%d\n",
           shots, total_events, max_ev, worst_overlap, worst_wall, failures);
    bool ok = failures == 0 && worst_overlap < 1e-6 && worst_wall < 1e-6;
    puts(ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
