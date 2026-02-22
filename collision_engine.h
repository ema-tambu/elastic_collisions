#ifndef COLLISION_ENGINE_H
#define COLLISION_ENGINE_H

#include "disk.h"
#include <vector>
#include <map>
#include <array>
#include <string>
#include <optional>
#include <limits>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <complex>

// Eigen Libraries for Polynomial Solving
// We suppress warnings because Eigen can be noisy with -Wextra
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wextra"
#pragma GCC diagnostic ignored "-Wpedantic"
#include <Eigen/Dense>
#include <unsupported/Eigen/Polynomials>
#pragma GCC diagnostic pop

// --- Collision Record Structure ---
template <typename T>
struct CollisionRecord {
    T time;
    std::size_t disk_index;
    std::optional<std::size_t> other_disk_index;
    std::optional<std::string> wall_name;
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

    // --- Polynomial Solver (The "Heavy Lifting") ---

    // Solves c[0]*x^4 + ... + c[4] = 0 for real positive roots <= max_t
    template <typename T>
    std::vector<T> solve_quartic_positive_roots(const std::array<T, 5>& coeffs_high_to_low, T max_t) {
        // Convert to Eigen format (Low-to-High power)
        Eigen::Matrix<T, 5, 1> poly_coeffs;
        for (int i = 0; i < 5; ++i) {
            poly_coeffs[i] = coeffs_high_to_low[4 - i];
        }

        auto valid_coeffs = clean_and_truncate_polynomial(poly_coeffs);
        if (valid_coeffs.size() == 0) {
            return {}; // No valid roots or invalid polynomial
        }
        // Now Eigen will solve it as a 4th, 3rd, 2nd, or 1st order safely!
        Eigen::PolynomialSolver<T, Eigen::Dynamic> solver;
        solver.compute(valid_coeffs);
        const auto roots = solver.roots();

        std::vector<T> valid_roots;

        // Tolerance for imaginary parts and time boundaries
        // We use a slightly looser tolerance for root finding to catch edge cases
        T root_eps = static_cast<T>(1e-9);

        for (int i = 0; i < roots.size(); ++i) {
            if (std::abs(roots[i].imag()) < root_eps) {
                T r_real = roots[i].real();
                if (r_real >= -root_eps && r_real <= max_t + root_eps) {
                    valid_roots.push_back(std::max(T{0.0}, r_real));
                }
            }
        }
        std::sort(valid_roots.begin(), valid_roots.end());
        return valid_roots;
    }

    // Symbolic Coefficients Generator (Translated from Python)
    template <typename T>
    std::array<T, 5> get_collision_coeffs_fast(
        T x0A, T y0A, T vxA, T vyA, T axA, T ayA,
        T x0B, T y0B, T vxB, T vyB, T axB, T ayB,
        T rA, T rB) {

        T x0 = 1.0*axA; T x1 = 1.0*axB; T x2 = 1.0*ayA; T x3 = 1.0*ayB;
        T x4 = 2.0*vxA; T x5 = 2.0*vyA; T x6 = 2.0*vxB; T x7 = 2.0*vyB;

        return {
            0.25*axA*axA - 0.5*axA*axB + 0.25*axB*axB + 0.25*ayA*ayA - 0.5*ayA*ayB + 0.25*ayB*ayB,
            vxA*x0 - vxA*x1 - vxB*x0 + vxB*x1 + vyA*x2 - vyA*x3 - vyB*x2 + vyB*x3,
            1.0*vxA*vxA + 1.0*vxB*vxB - vxB*x4 + 1.0*vyA*vyA + 1.0*vyB*vyB - vyB*x5 + x0*x0A - x0*x0B - x0A*x1 + x0B*x1 + x2*y0A - x2*y0B - x3*y0A + x3*y0B,
            x0A*x4 - x0A*x6 - x0B*x4 + x0B*x6 + x5*y0A - x5*y0B - x7*y0A + x7*y0B,
            -1.0*rA*rA - 2.0*rA*rB - 1.0*rB*rB + 1.0*x0A*x0A - 2.0*x0A*x0B + 1.0*x0B*x0B + 1.0*y0A*y0A - 2.0*y0A*y0B + 1.0*y0B*y0B
        };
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

    // --- Disk-Disk Collision ---
    template <typename T>
    T collision_disk_disk(const Disk<T>& d1, const Disk<T>& d2) {
        // Internal state struct to mimic Python's mutable state dictionary
        struct State {
            T x, y, vx, vy;
        };

        State sA = {d1.center.x, d1.center.y, d1.velocity.x, d1.velocity.y};
        State sB = {d2.center.x, d2.center.y, d2.velocity.x, d2.velocity.y};

        T friction_a = static_cast<T>(mu * g);
        T current_time = 0.0;
        int max_iterations = 3;

        for (int iter = 0; iter < max_iterations; ++iter) {
            // A. Calculate Stop Times
            T vA_mag = std::hypot(sA.vx, sA.vy);
            T vB_mag = std::hypot(sB.vx, sB.vy);

            T t_stop_A = (vA_mag > 1e-9) ? vA_mag / friction_a : 0.0;
            T t_stop_B = (vB_mag > 1e-9) ? vB_mag / friction_a : 0.0;

            if (t_stop_A == 0 && t_stop_B == 0) return std::numeric_limits<T>::infinity();

            T max_valid_t = 0.0;
            if (t_stop_A > 1e-9 && t_stop_B > 1e-9) max_valid_t = std::min(t_stop_A, t_stop_B);
            else if (t_stop_A > 1e-9) max_valid_t = t_stop_A;
            else if (t_stop_B > 1e-9) max_valid_t = t_stop_B;

            // B. Solve Polynomial
            T axA = 0, ayA = 0, axB = 0, ayB = 0;

            if (vA_mag > 1e-9) {
                axA = -friction_a * sA.vx / vA_mag;
                ayA = -friction_a * sA.vy / vA_mag;
            }
            if (vB_mag > 1e-9) {
                axB = -friction_a * sB.vx / vB_mag;
                ayB = -friction_a * sB.vy / vB_mag;
            }

            auto coeffs = get_collision_coeffs_fast(
                sA.x, sA.y, sA.vx, sA.vy, axA, ayA,
                sB.x, sB.y, sB.vx, sB.vy, axB, ayB,
                d1.radius, d2.radius
            );

            auto valid_roots = solve_quartic_positive_roots(coeffs, max_valid_t);

            // Filter out tiny roots (already colliding or numerical noise)
            for (T r : valid_roots) {
                if (r > eps_tol) {
                    return current_time + r;
                }
            }

            // C. Advance Simulation
            T dt = max_valid_t;
            current_time += dt;

            // Helper to update one disk state
            auto update_disk = [&](State& s, T ax, T ay, T t_stop) {
                T v_mag = std::hypot(s.vx, s.vy);
                if (v_mag > 1e-9) {
                    s.x += s.vx * dt + 0.5 * ax * dt * dt;
                    s.y += s.vy * dt + 0.5 * ay * dt * dt;

                    if (std::abs(t_stop - dt) < 1e-7) {
                        s.vx = 0.0; s.vy = 0.0;
                    } else {
                        s.vx += ax * dt;
                        s.vy += ay * dt;
                    }
                }
            };

            update_disk(sA, axA, ayA, t_stop_A);
            update_disk(sB, axB, ayB, t_stop_B);
        }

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

        // Find the minimum collision time
        auto min_it = std::min_element(events.begin(), events.end(),
            [](const auto& a, const auto& b) { return a.time < b.time; });
        T min_time = min_it->time;

        std::cout << "Minimum collision time: " << min_time << "\n";

        // Identify all events happening at min_time (within tolerance)
        int resolved_count = 0;
        for (const auto& event : events) {
            if (std::abs(event.time - min_time) > eps_tol) continue;

            resolved_count++;
            Disk<T>& diskA = disks[event.disk_index];

            // --- Disk-Wall Collision ---
            if (event.wall_name) {
                std::string w_name = *event.wall_name;
                std::cout << "Disk-Wall collision: Disk " << event.disk_index << " & Wall " << w_name << std::endl;
                const auto& line = wall_lines.at(w_name);
                auto [a, b, c] = line;

                // Normal vector (a, b) normalized
                Vec2<T> normal{a, b};
                normal = normal * (1.0 / normal.norm());
                T v_dot_n = dot(diskA.velocity, normal);
                diskA.velocity = diskA.velocity - (normal * (2.0 * v_dot_n));

                std::cout << "Updated velocity of disk: (" << diskA.velocity.x << ", "
                          << diskA.velocity.y << ")\n";
            }
            // --- Disk-Disk Collision ---
            else if (event.other_disk_index) {
                Disk<T>& diskB = disks[*event.other_disk_index];
                std::cout << "Disk-Disk collision: Disk " << event.disk_index << " & Disk " << *event.other_disk_index << "\n";

                Vec2<T> normal = diskB.center - diskA.center;
                T dist = normal.norm();
                normal = normal * (1.0 / dist);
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

private:
    template <typename T>
    Eigen::Matrix<T, Eigen::Dynamic, 1> clean_and_truncate_polynomial(
    const Eigen::Matrix<T, 5, 1>& coeffs,
    T epsilon = static_cast<T>(1e-8))
    {
        // 1. Check for NaNs or Infs
        if (!coeffs.allFinite()) {
            return Eigen::Matrix<T, 0, 1>(); // Return empty
        }

        // 2. Find the actual highest degree by stripping trailing near-zeros
        int effective_degree = 4;
        while (effective_degree > 0 && std::abs(coeffs[effective_degree]) <= epsilon) {
            effective_degree--;
        }

        // 3. If only the constant term remains (Degree 0), there are no valid roots
        if (effective_degree == 0) {
            return Eigen::Matrix<T, 0, 1>(); // Return empty
        }

        // 4. Return the truncated vector. Eigen will now see it as the correct degree.
        return coeffs.head(effective_degree + 1);
    }
};

#endif // COLLISION_ENGINE_H