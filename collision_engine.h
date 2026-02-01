#ifndef COLLISION_ENGINE_H
#define COLLISION_ENGINE_H

#include "disk.h"
#include <utility>
#include <vector>
#include <map>
#include <array>
#include <string>
#include <optional>
#include <limits>
#include <cmath>
#include <algorithm>
#include <iostream> // Added for print debugging

// --- Collision Record Structure ---
template <typename T>
struct CollisionRecord {
    T time;
    std::size_t disk_index;
    std::optional<std::size_t> other_disk_index;
    std::optional<std::string> wall_name;
    // Constructor
    CollisionRecord(T t, const std::size_t d_idx, const std::optional<std::size_t> od_idx = std::nullopt,
                    std::optional<std::string> w_name = std::nullopt)
        : time(t), disk_index(d_idx), other_disk_index(od_idx), wall_name(std::move(w_name)) {}
};

class CollisionEngine {
public:
    double mu{0.1};      // Default friction
    double g{9.80665};   // Default gravity
    double eps_tol{1e-12};

    explicit CollisionEngine(const double friction = 0.1, const double gravity = 9.80665, const double tolerance = 1e-12)
        : mu(friction), g(gravity), eps_tol(tolerance) {}

    // --- Math Helpers ---

    template <typename T>
    static T dot(Vec2<T> v1, Vec2<T> v2) {
        return v1.x * v2.x + v1.y * v2.y;
    }

    template <typename T>
    std::optional<std::pair<T, T>> solve_2x2(T a1, T b1, T c1, T a2, T b2, T c2) const {
        T det = a1 * b2 - a2 * b1;
        if (std::abs(det) < eps_tol) return std::nullopt;
        return std::make_pair((c1 * b2 - b1 * c2) / det, (a1 * c2 - c1 * a2) / det);
    }

    // --- Core Physics Logic ---

    template <typename T>
    std::vector<Vec2<T>> circle_centers_tangent_to_wall_on_line(
        const std::array<T, 3>& wall_line,
        const std::array<T, 3>& constraint_line,
        T r) const {

        std::vector<Vec2<T>> solutions;
        auto [a_w, b_w, c_w] = wall_line;
        auto [a_t, b_t, c_t] = constraint_line;

        if (r < 0 || (std::abs(a_w) < eps_tol && std::abs(b_w) < eps_tol) ||
           (std::abs(a_t) < eps_tol && std::abs(b_t) < eps_tol)) return {};

        T L_w = std::hypot(a_w, b_w);
        T target_distance = r * L_w;
        T signs[] = {1.0, -1.0};

        for (T sign : signs) {
            auto res = solve_2x2(a_t, b_t, -c_t, a_w, b_w, -(c_w - sign * target_distance));
            if (res) {
                T x = res->first;
                T y = res->second;
                // Double check solution validity
                if (std::abs(a_t*x + b_t*y + c_t) < eps_tol &&
                    std::abs(a_w*x + b_w*y + c_w - sign * target_distance) < eps_tol) {

                    bool duplicate = false;
                    for (const auto& s : solutions) {
                         if (std::hypot(s.x - x, s.y - y) < eps_tol) { duplicate = true; break; }
                    }
                    if (!duplicate) solutions.push_back({x, y});
                }
            }
        }
        return solutions;
    }

    template <typename T>
    T travel_with_friction(Vec2<T> A, Vec2<T> B, Vec2<T> v, T mu_val, T g_val) const {
        Vec2<T> d_vec = B - A;
        T v0 = v.norm();
        if (std::abs(d_vec.x) < eps_tol && std::abs(d_vec.y) < eps_tol) return 0.0;
        if (v0 < eps_tol) return std::numeric_limits<T>::infinity();

        T ux = v.x / v0, uy = v.y / v0;
        T s_target = d_vec.x * ux + d_vec.y * uy;

        if (s_target <= eps_tol) return std::numeric_limits<T>::infinity();

        T a = mu_val * g_val;
        if (a <= eps_tol) return s_target / v0;

        T disc = v0 * v0 - 2.0 * a * s_target;
        if (disc >= -eps_tol) {
            if (disc < 0) disc = 0.0;
            return (v0 - std::sqrt(disc)) / a;
        }
        return std::numeric_limits<T>::infinity();
    }

    // --- API Methods ---

    template <typename T>
    T collision_disk_line(const Disk<T>& disk, const std::array<T, 3>& line) {
        Vec2<T> A = disk.center;
        Vec2<T> V = disk.velocity;
        T a_t = -V.y, b_t = V.x, c_t = V.y * A.x - V.x * A.y;

        auto candidates = circle_centers_tangent_to_wall_on_line(line, {a_t, b_t, c_t}, disk.radius);
        if (candidates.empty()) return std::numeric_limits<T>::infinity();

        T min_time = std::numeric_limits<T>::infinity();
        for (const auto& B : candidates) {
            T t = travel_with_friction(A, B, V, static_cast<T>(mu), static_cast<T>(g));
            if (t < min_time && t >= static_cast<T>(eps_tol)) min_time = t;
        }
        return min_time;
    }

    // TODO: Implement this
    template <typename T>
    T collision_disk_disk(const Disk<T>& /*d1*/, const Disk<T>& /*d2*/) {
        return std::numeric_limits<T>::infinity();
    }

    // --- Resolve Collisions ---
    template <typename T>
    void resolve_collisions(
        const std::vector<CollisionRecord<T>>& events,
        std::vector<Disk<T>>& disks,
        const std::map<std::string, std::array<T, 3>>& wall_lines) {

        if (events.empty()) return;

        std::cout << "Resolving collisions...\n";

        // 1. Find the minimum collision time
        auto min_it = std::min_element(events.begin(), events.end(),
            [](const auto& a, const auto& b) { return a.time < b.time; });
        T min_time = min_it->time;

        std::cout << "Minimum collision time: " << min_time << "\n";

        // 2. Identify all events happening at min_time (within tolerance)
        int resolved_count = 0;
        for (const auto& event : events) {
            if (std::abs(event.time - min_time) > eps_tol) continue;

            resolved_count++;
            Disk<T>& diskA = disks[event.disk_index];

            // --- Disk-Wall Collision ---
            if (event.wall_name) {
                std::string w_name = *event.wall_name;
                std::cout << "Disk-Wall collision between disk at (" << diskA.center.x << ","
                          << diskA.center.y << ") and wall '" << w_name << "'\n";

                const auto& line = wall_lines.at(w_name);
                auto [a, b, c] = line;

                // Normal vector (a, b) normalized
                Vec2<T> normal{a, b};
                T n_mag = normal.norm();
                normal = normal * (1.0 / n_mag); // normalize

                // Reflect velocity: v_new = v_old - 2 * (v_old . n) * n
                T v_dot_n = dot(diskA.velocity, normal);

                // Only reflect if moving INTO the wall (v . n < 0 if normal points out)
                // Note: Our walls point INTO the table?
                // Left: 1x= -5 -> 1x + 5 = 0. Normal (1,0) points Right (Into table). Correct.
                // Right: 1x = 5 -> 1x - 5 = 0. Normal (1,0) points Right (Out of table).
                // Wait, if normal points out, we need to check sign.
                // Simple reflection applies regardless of direction for infinite lines,
                // but for stability we often check. Standard reflection formula works unconditionally.

                diskA.velocity = diskA.velocity - (normal * (2.0 * v_dot_n));

                std::cout << "Updated velocity of disk: (" << diskA.velocity.x << ", "
                          << diskA.velocity.y << ")\n";
            }
            // --- Disk-Disk Collision ---
            else if (event.other_disk_index) {
                Disk<T>& diskB = disks[*event.other_disk_index];

                // Avoid double processing (A-B and B-A are separate events in list?)
                // Your current compute_collisions adds {i, j}. It does NOT add {j, i}.
                // So we are safe processing every event we find.

                std::cout << "Disk-Disk collision between disks at (" << diskA.center.x
                          << "," << diskA.center.y << ") and (" << diskB.center.x
                          << "," << diskB.center.y << ")\n";

                Vec2<T> normal = diskB.center - diskA.center;
                T dist = normal.norm();
                normal = normal * (1.0 / dist); // normalize

                // Tangent is (-ny, nx)
                Vec2<T> tangent{-normal.y, normal.x};

                T vA_n = dot(diskA.velocity, normal);
                T vA_t = dot(diskA.velocity, tangent);
                T vB_n = dot(diskB.velocity, normal);
                T vB_t = dot(diskB.velocity, tangent);

                T mA = diskA.mass;
                T mB = diskB.mass;
                T total_mass = mA + mB;

                // 1D Elastic Collision along normal
                T vA_n_new = ((mA - mB) * vA_n + 2.0 * mB * vB_n) / total_mass;
                T vB_n_new = ((2.0 * mA) * vA_n + (mB - mA) * vB_n) / total_mass;

                // Update velocities (Tangent components stay same)
                diskA.velocity = (normal * vA_n_new) + (tangent * vA_t);
                diskB.velocity = (normal * vB_n_new) + (tangent * vB_t);

                std::cout << "Updated velocities: DiskA (" << diskA.velocity.x << ","
                          << diskA.velocity.y << "), DiskB (" << diskB.velocity.x
                          << "," << diskB.velocity.y << ")\n";
            }
        }

        if (resolved_count == 0) {
            std::cout << "Warning: No collisions resolved (mismatch in time?)\n";
        }
    }
};

#endif // COLLISION_ENGINE_H