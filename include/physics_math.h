#pragma once

#include <vector>
#include <array>
#include <complex>
#include <cmath>
#include <limits>
#include <concepts>
#include <algorithm>
#include <unsupported/Eigen/Polynomials>
#include "disk.h"

namespace PhysicsMath {

    // C++ alternative to Python's Union return type for travel_with_friction
    template <FloatType T>
    struct TravelResult {
        bool reached_target;
        T time;
        std::array<T, 2> stop_pos;
    };

    // 1. The SymPy Coefficients Generator
    template <FloatType T>
    inline std::vector<T> get_collision_coeffs_fast(
        T x0A, T y0A, T vxA, T vyA, T axA, T ayA,
        T x0B, T y0B, T vxB, T vyB, T axB, T ayB,
        T rA, T rB) 
    {
        T x0 = static_cast<T>(1.0) * axA;
        T x1 = static_cast<T>(1.0) * axB;
        T x2 = static_cast<T>(1.0) * ayA;
        T x3 = static_cast<T>(1.0) * ayB;
        T x4 = static_cast<T>(2.0) * vxA;
        T x5 = static_cast<T>(2.0) * vyA;
        T x6 = static_cast<T>(2.0) * vxB;
        T x7 = static_cast<T>(2.0) * vyB;

        return {
            static_cast<T>(0.25)*axA*axA - static_cast<T>(0.5)*axA*axB + static_cast<T>(0.25)*axB*axB + static_cast<T>(0.25)*ayA*ayA - static_cast<T>(0.5)*ayA*ayB + static_cast<T>(0.25)*ayB*ayB,
            vxA*x0 - vxA*x1 - vxB*x0 + vxB*x1 + vyA*x2 - vyA*x3 - vyB*x2 + vyB*x3,
            static_cast<T>(1.0)*vxA*vxA + static_cast<T>(1.0)*vxB*vxB - vxB*x4 + static_cast<T>(1.0)*vyA*vyA + static_cast<T>(1.0)*vyB*vyB - vyB*x5 + x0*x0A - x0*x0B - x0A*x1 + x0B*x1 + x2*y0A - x2*y0B - x3*y0A + x3*y0B,
            x0A*x4 - x0A*x6 - x0B*x4 + x0B*x6 + x5*y0A - x5*y0B - x7*y0A + x7*y0B,
            -static_cast<T>(1.0)*rA*rA - static_cast<T>(2.0)*rA*rB - static_cast<T>(1.0)*rB*rB + static_cast<T>(1.0)*x0A*x0A - static_cast<T>(2.0)*x0A*x0B + static_cast<T>(1.0)*x0B*x0B + static_cast<T>(1.0)*y0A*y0A - static_cast<T>(2.0)*y0A*y0B + static_cast<T>(1.0)*y0B*y0B
        };
    }

    // 2. The np.roots replacement: returns ALL real roots (any sign).
    //    The caller decides which ones are physical collisions.
    template <FloatType T>
    inline std::vector<T> solve_real_roots(const std::vector<T>& numpy_coeffs, T eps_tol) {
        std::vector<T> valid_roots;
        if (numpy_coeffs.empty()) return valid_roots;

        // Strip vanishing leading coefficients. They appear whenever both disks
        // decelerate along the same direction (equal accelerations -> the t^4 and
        // t^3 terms cancel). Eigen's solver requires a non-zero leading term:
        // with NDEBUG it silently produces garbage roots, without it aborts.
        T scale = static_cast<T>(0.0);
        for (T c : numpy_coeffs) scale = std::max(scale, std::abs(c));
        if (scale == static_cast<T>(0.0)) return valid_roots;

        size_t lead = 0;
        const T rel_tol = std::numeric_limits<T>::epsilon() * static_cast<T>(16.0);
        while (lead < numpy_coeffs.size() && std::abs(numpy_coeffs[lead]) <= rel_tol * scale) {
            ++lead;
        }
        const size_t n = numpy_coeffs.size() - lead;   // number of remaining coefficients
        if (n < 2) return valid_roots;                 // constant polynomial: no roots

        if (n == 2) {                                  // linear: c0*t + c1 = 0
            valid_roots.push_back(-numpy_coeffs[lead + 1] / numpy_coeffs[lead]);
            return valid_roots;
        }

        Eigen::Matrix<T, Eigen::Dynamic, 1> eigen_coeffs(n);
        for (size_t i = 0; i < n; ++i) {
            eigen_coeffs[i] = numpy_coeffs[numpy_coeffs.size() - 1 - i];
        }

        Eigen::PolynomialSolver<T, Eigen::Dynamic> solver;
        solver.compute(eigen_coeffs);

        const auto& roots = solver.roots();
        for (int i = 0; i < roots.size(); ++i) {
            if (std::abs(roots[i].imag()) < eps_tol) {
                valid_roots.push_back(roots[i].real());
            }
        }
        return valid_roots;
    }

    // 3. Wall tangent solver
    template <FloatType T>
    inline std::vector<std::array<T, 2>> circle_centers_tangent_to_wall_on_line(
        const std::array<T, 3>& wall_line,
        const std::array<T, 3>& constraint_line,
        T r, T tol) 
    {
        T a_w = wall_line[0], b_w = wall_line[1], c_w = wall_line[2];
        T a_t = constraint_line[0], b_t = constraint_line[1], c_t = constraint_line[2];

        T L_w = std::sqrt(a_w*a_w + b_w*b_w);
        T target_distance = r * L_w;
        
        std::vector<std::array<T, 2>> solutions;
        T signs[2] = {static_cast<T>(1.0), static_cast<T>(-1.0)};

        for (T sign : signs) {
            T current_c_w = c_w - sign * target_distance;
            
            // a_t*x + b_t*y = -c_t
            // a_w*x + b_w*y = -current_c_w
            T det = a_t * b_w - a_w * b_t;
            if (std::abs(det) < tol) continue;

            T e_ = -c_t;
            T f_ = -current_c_w;

            T x = (e_ * b_w - b_t * f_) / det;
            T y = (a_t * f_ - e_ * a_w) / det;

            if (std::abs(a_t*x + b_t*y + c_t) < tol && 
                std::abs(a_w*x + b_w*y + current_c_w) < tol) {
                
                // Duplicate check
                bool is_duplicate = false;
                for (const auto& existing : solutions) {
                    T dx = x - existing[0];
                    T dy = y - existing[1];
                    if (std::sqrt(dx*dx + dy*dy) < tol) {
                        is_duplicate = true;
                        break;
                    }
                }
                if (!is_duplicate) {
                    solutions.push_back({x, y});
                }
            }
        }
        return solutions;
    }

    // 4. Travel with friction
    template <FloatType T>
    inline TravelResult<T> travel_with_friction(
        const std::array<T, 2>& A, const std::array<T, 2>& B,
        const std::array<T, 2>& v, T mu, T g) 
    {
        T xA = A[0], yA = A[1];
        T xB = B[0], yB = B[1];
        T vx = v[0], vy = v[1];

        T dx = xB - xA;
        T dy = yB - yA;
        T v0 = std::sqrt(vx*vx + vy*vy);

        if (v0 == static_cast<T>(0.0)) {
            if (dx == static_cast<T>(0.0) && dy == static_cast<T>(0.0)) {
                return {true, static_cast<T>(0.0), {xA, yA}};
            }
            return {false, static_cast<T>(0.0), {xA, yA}};
        }

        T ux = vx / v0;
        T uy = vy / v0;
        T s_target = dx*ux + dy*uy;

        if (s_target <= static_cast<T>(0.0)) {
            T inf = std::numeric_limits<T>::infinity();
            return {true, s_target < static_cast<T>(0.0) ? inf : static_cast<T>(0.0), {xA, yA}};
        }

        T a = mu * g;
        if (a <= static_cast<T>(0.0)) {
            return {true, s_target / v0, {xB, yB}};
        }

        T disc = v0*v0 - static_cast<T>(2.0)*a*s_target;
        if (disc >= static_cast<T>(0.0)) {
            return {true, (v0 - std::sqrt(disc)) / a, {xB, yB}};
        }

        // Cannot reach B
        T s_stop = (v0*v0) / (static_cast<T>(2.0)*a);
        T t_stop = v0 / a;
        T x_stop = xA + ux * s_stop;
        T y_stop = yA + uy * s_stop;

        return {false, t_stop, {x_stop, y_stop}};
    }

} // namespace PhysicsMath