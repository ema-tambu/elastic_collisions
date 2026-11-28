#pragma once

#include "disk.h"
#include "physics_math.h"
#include <vector>
#include <string>
#include <unordered_map>
#include <cmath>
#include <limits>
#include <algorithm>
#include <iostream>

// A wall is the line a*x + b*y + c = 0. If `bounded`, only the segment p0-p1
// of that line is solid (e.g. the side walls next to a goal mouth).
template <FloatType T>
struct Wall {
    std::string key;
    std::array<T, 3> line;
    bool bounded = false;
    std::array<T, 2> p0{}, p1{};
};

// A fixed circular obstacle with infinite mass (e.g. a goal post, which also
// caps the exposed end of a wall segment).
template <FloatType T>
struct Post {
    std::array<T, 2> center;
    T radius;
};

enum class CollisionKind { DiskDisk, DiskWall, DiskPost };

template <FloatType T>
struct CollisionEvent {
    T time;
    CollisionKind kind;
    int diskA_id;
    int other_id;         // disk B id, wall index or post index depending on kind
};

template <FloatType T>
class CollisionEngine {
public:
    T mu;
    T g;
    T eps_tol;
    bool verbose = true;  // print progress to stdout (disabled in the web build)
    T contact_tol = static_cast<T>(1e-9);  // gap below which two bodies count as touching

    // Constructor with your default values
    CollisionEngine(T friction_coefficient = static_cast<T>(0.1),
                    T gravity_acceleration = static_cast<T>(9.80665),
                    T eps_tolerance = static_cast<T>(1e-12))
        : mu(friction_coefficient), g(gravity_acceleration), eps_tol(eps_tolerance) {}

    // 1. Disk - Line Collision
    T collision_disk_line(const Disk<T>& disk, const std::array<T, 3>& line) const {
        auto A = disk.center;
        auto V = disk.velocity;

        // Already in contact with the wall and moving into it -> immediate bounce.
        // (Happens when a disk touching a wall is hit by another disk; the
        // tangent-point construction below would return t ~ 0 and be discarded.)
        {
            T L = std::sqrt(line[0]*line[0] + line[1]*line[1]);
            T signed_dist = (line[0]*A[0] + line[1]*A[1] + line[2]) / L;
            T v_normal = (line[0]*V[0] + line[1]*V[1]) / L;   // along +normal
            bool moving_into_wall = (signed_dist > 0) ? (v_normal < 0) : (v_normal > 0);
            if (moving_into_wall && std::abs(signed_dist) - disk.radius <= contact_tol) {
                return static_cast<T>(0.0);
            }
        }

        std::array<T, 3> trajectory_line = {
            -V[1], 
             V[0], 
             V[1]*A[0] - V[0]*A[1]
        };

        auto B_solutions = PhysicsMath::circle_centers_tangent_to_wall_on_line(line, trajectory_line, disk.radius, eps_tol);
        
        if (B_solutions.empty()) {
            return std::numeric_limits<T>::infinity();
        }

        std::array<T, 2> B;
        if (B_solutions.size() == 2) {
            // Choose the B that is closer to A
            T d1_x = B_solutions[0][0] - A[0], d1_y = B_solutions[0][1] - A[1];
            T d2_x = B_solutions[1][0] - A[0], d2_y = B_solutions[1][1] - A[1];
            T dist1 = d1_x*d1_x + d1_y*d1_y;
            T dist2 = d2_x*d2_x + d2_y*d2_y;
            B = (dist1 < dist2) ? B_solutions[0] : B_solutions[1];
        } else {
            B = B_solutions[0];
        }

        auto travel_res = PhysicsMath::travel_with_friction(A, B, V, mu, g);
        
        if (!travel_res.reached_target || travel_res.time <= eps_tol) {
            return std::numeric_limits<T>::infinity();
        }
        
        return travel_res.time;
    }

    // 1b. Disk - bounded wall segment.
    // The center moves along the unit direction u with travelled distance s(t);
    // its signed distance to the line is d(s) = d0 + s * (n.u). Contact happens
    // when |d| = r on the side the disk is on, and counts only if the contact
    // point lies on the segment (its ends are covered by posts).
    T collision_disk_segment(const Disk<T>& disk, const Wall<T>& wall) const {
        const T inf = std::numeric_limits<T>::infinity();
        const T vx = disk.velocity[0], vy = disk.velocity[1];
        const T v = std::sqrt(vx*vx + vy*vy);
        if (v == static_cast<T>(0.0)) return inf;
        const T ux = vx / v, uy = vy / v;

        const T L = std::sqrt(wall.line[0]*wall.line[0] + wall.line[1]*wall.line[1]);
        const T nx = wall.line[0] / L, ny = wall.line[1] / L;
        const T d0 = nx*disk.center[0] + ny*disk.center[1] + wall.line[2] / L;
        const T side = (d0 >= static_cast<T>(0.0)) ? static_cast<T>(1.0) : static_cast<T>(-1.0);
        const T approach = -side * (nx*ux + ny*uy);           // > 0 when moving towards the line
        if (approach <= static_cast<T>(0.0)) return inf;

        T s = (std::abs(d0) - disk.radius) / approach;        // distance travelled to contact
        if (s < -contact_tol / approach) return inf;          // already past the face: only a post can be hit
        s = std::max(s, static_cast<T>(0.0));

        // contact point = center at contact, projected onto the line
        const T cx = disk.center[0] + s*ux - side*disk.radius*nx;
        const T cy = disk.center[1] + s*uy - side*disk.radius*ny;
        const T ex = wall.p1[0] - wall.p0[0], ey = wall.p1[1] - wall.p0[1];
        const T len = std::sqrt(ex*ex + ey*ey);
        const T along = ((cx - wall.p0[0])*ex + (cy - wall.p0[1])*ey) / len;
        if (along < -contact_tol || along > len + contact_tol) return inf;

        if (s == static_cast<T>(0.0)) return static_cast<T>(0.0);
        const T a = mu * g;
        if (a <= static_cast<T>(0.0)) return s / v;
        const T disc = v*v - static_cast<T>(2.0)*a*s;
        if (disc < static_cast<T>(0.0)) return inf;            // stops before reaching it
        return s / ((v + std::sqrt(disc)) / static_cast<T>(2.0));  // = (v - sqrt(disc)) / a, stable form
    }

    // 1c. Disk - fixed post: a disk-disk collision against a motionless partner.
    T collision_disk_post(const Disk<T>& disk, const Post<T>& post) const {
        Disk<T> fixed{-1, post.radius, static_cast<T>(1.0), post.center, {static_cast<T>(0.0), static_cast<T>(0.0)}};
        return collision_disk_disk(disk, fixed);
    }

    // 2. Disk - Disk Collision
    T collision_disk_disk(const Disk<T>& diskA, const Disk<T>& diskB) const {
        T a_fric = mu * g;
        
        // Local state for phase advancement
        T xA = diskA.center[0], yA = diskA.center[1];
        T vAx = diskA.velocity[0], vAy = diskA.velocity[1];
        T xB = diskB.center[0], yB = diskB.center[1];
        T vBx = diskB.velocity[0], vBy = diskB.velocity[1];

        T current_time = static_cast<T>(0.0);
        int max_iterations = 3;

        for (int iter = 0; iter < max_iterations; ++iter) {
            T vA_mag = std::sqrt(vAx*vAx + vAy*vAy);
            T vB_mag = std::sqrt(vBx*vBx + vBy*vBy);

            T t_stop_A = (vA_mag > static_cast<T>(1e-9)) ? (vA_mag / a_fric) : static_cast<T>(0.0);
            T t_stop_B = (vB_mag > static_cast<T>(1e-9)) ? (vB_mag / a_fric) : static_cast<T>(0.0);

            if (t_stop_A == static_cast<T>(0.0) && t_stop_B == static_cast<T>(0.0)) {
                return std::numeric_limits<T>::infinity();
            }

            T max_valid_t = std::numeric_limits<T>::infinity();
            if (t_stop_A > static_cast<T>(1e-9)) max_valid_t = std::min(max_valid_t, t_stop_A);
            if (t_stop_B > static_cast<T>(1e-9)) max_valid_t = std::min(max_valid_t, t_stop_B);

            T axA = static_cast<T>(0.0), ayA = static_cast<T>(0.0);
            if (vA_mag > static_cast<T>(1e-9)) {
                axA = -a_fric * vAx / vA_mag;
                ayA = -a_fric * vAy / vA_mag;
            }

            T axB = static_cast<T>(0.0), ayB = static_cast<T>(0.0);
            if (vB_mag > static_cast<T>(1e-9)) {
                axB = -a_fric * vBx / vB_mag;
                ayB = -a_fric * vBy / vB_mag;
            }

            auto coeffs = PhysicsMath::get_collision_coeffs_fast(
                xA, yA, vAx, vAy, axA, ayA,
                xB, yB, vBx, vBy, axB, ayB,
                diskA.radius, diskB.radius
            );

            auto real_roots = PhysicsMath::solve_real_roots(coeffs, eps_tol);

            // A root of f(t) = |pB - pA|^2 - (rA + rB)^2 is a physical impact only
            // if the disks are approaching there, i.e. f'(t) < 0. This rejects the
            // t ~ 0 root of a pair that has just bounced (separating), while still
            // catching a pair that is touching and moving into each other, which a
            // plain "t > eps" filter would miss (the disks would pass through).
            T min_valid_root = std::numeric_limits<T>::infinity();
            for (T r : real_roots) {
                if (r >= -static_cast<T>(1e-9) && r <= max_valid_t + static_cast<T>(1e-9)) {
                    T t = std::max(static_cast<T>(0.0), r);
                    T df = ((static_cast<T>(4.0)*coeffs[0]*t + static_cast<T>(3.0)*coeffs[1])*t
                            + static_cast<T>(2.0)*coeffs[2])*t + coeffs[3];
                    if (df < static_cast<T>(0.0)) {
                        min_valid_root = std::min(min_valid_root, t);
                    }
                }
            }

            if (min_valid_root != std::numeric_limits<T>::infinity()) {
                return current_time + min_valid_root;
            }

            // Advance Phase
            T dt = max_valid_t;
            current_time += dt;

            // Update A
            if (vA_mag > static_cast<T>(1e-9)) {
                xA += vAx*dt + static_cast<T>(0.5)*axA*dt*dt;
                yA += vAy*dt + static_cast<T>(0.5)*ayA*dt*dt;
                if (std::abs(t_stop_A - dt) < static_cast<T>(1e-7)) {
                    vAx = static_cast<T>(0.0);
                    vAy = static_cast<T>(0.0);
                } else {
                    vAx += axA*dt;
                    vAy += ayA*dt;
                }
            }

            // Update B
            if (vB_mag > static_cast<T>(1e-9)) {
                xB += vBx*dt + static_cast<T>(0.5)*axB*dt*dt;
                yB += vBy*dt + static_cast<T>(0.5)*ayB*dt*dt;
                if (std::abs(t_stop_B - dt) < static_cast<T>(1e-7)) {
                    vBx = static_cast<T>(0.0);
                    vBy = static_cast<T>(0.0);
                } else {
                    vBx += axB*dt;
                    vBy += ayB*dt;
                }
            }
        }
        return std::numeric_limits<T>::infinity();
    }

    // 3. Resolve Collisions
    void resolve_collisions(const std::vector<CollisionEvent<T>>& collisions,
                            std::vector<Disk<T>>& disks,
                            const std::vector<Wall<T>>& walls,
                            const std::vector<Post<T>>& posts = {}) const
    {
        if (collisions.empty()) return;

        T min_time = std::numeric_limits<T>::infinity();
        for (const auto& c : collisions) {
            min_time = std::min(min_time, c.time);
        }

        if (verbose) std::cout << "Resolving collisions... Minimum time: " << min_time << "\n";

        for (const auto& c : collisions) {
            if (std::abs(c.time - min_time) >= eps_tol) continue;

            if (c.kind == CollisionKind::DiskDisk) {
                Disk<T>& diskA = disks[c.diskA_id];
                Disk<T>& diskB = disks[c.other_id];

                T nx = diskB.center[0] - diskA.center[0];
                T ny = diskB.center[1] - diskA.center[1];
                T n_mag = std::sqrt(nx*nx + ny*ny);
                nx /= n_mag; ny /= n_mag;
                T tx = -ny; T ty = nx;

                T vA_n = diskA.velocity[0]*nx + diskA.velocity[1]*ny;
                T vA_t = diskA.velocity[0]*tx + diskA.velocity[1]*ty;
                T vB_n = diskB.velocity[0]*nx + diskB.velocity[1]*ny;
                T vB_t = diskB.velocity[0]*tx + diskB.velocity[1]*ty;

                T mA = diskA.mass;
                T mB = diskB.mass;

                T vA_n_new = ((mA - mB) / (mA + mB)) * vA_n + ((static_cast<T>(2.0) * mB) / (mA + mB)) * vB_n;
                T vB_n_new = ((static_cast<T>(2.0) * mA) / (mA + mB)) * vA_n + ((mB - mA) / (mA + mB)) * vB_n;

                diskA.velocity[0] = vA_n_new * nx + vA_t * tx;
                diskA.velocity[1] = vA_n_new * ny + vA_t * ty;
                
                diskB.velocity[0] = vB_n_new * nx + vB_t * tx;
                diskB.velocity[1] = vB_n_new * ny + vB_t * ty;

            } else if (c.kind == CollisionKind::DiskPost) {
                // Infinite-mass obstacle: reflect the normal velocity component.
                Disk<T>& disk = disks[c.diskA_id];
                const auto& post = posts[c.other_id];
                T nx = disk.center[0] - post.center[0];
                T ny = disk.center[1] - post.center[1];
                T n_mag = std::sqrt(nx*nx + ny*ny);
                nx /= n_mag; ny /= n_mag;
                T v_n = disk.velocity[0]*nx + disk.velocity[1]*ny;
                if (v_n < static_cast<T>(0.0)) {
                    disk.velocity[0] -= static_cast<T>(2.0) * v_n * nx;
                    disk.velocity[1] -= static_cast<T>(2.0) * v_n * ny;
                }
            } else {
                Disk<T>& disk = disks[c.diskA_id];
                const auto& wall = walls[c.other_id].line;

                // Mirror the velocity across the wall: v -= 2 (v.n) n, n = (a, b)/|(a, b)|
                T n_mag = std::sqrt(wall[0]*wall[0] + wall[1]*wall[1]);
                T nx = wall[0] / n_mag, ny = wall[1] / n_mag;
                T v_n = disk.velocity[0]*nx + disk.velocity[1]*ny;
                disk.velocity[0] -= static_cast<T>(2.0) * v_n * nx;
                disk.velocity[1] -= static_cast<T>(2.0) * v_n * ny;
            }
        }
    }
};