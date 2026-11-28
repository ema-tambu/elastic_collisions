#pragma once

#include "disk.h"
#include "collision_engine.h"
#include <vector>
#include <string>
#include <unordered_map>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <iomanip>
#include <fstream>
#include <numbers>
#include <stdexcept>

template <FloatType T>
class Table {
public:
    T width;
    T height;
    T left, right, bottom, top;
    T max_velocity;
    T eps_tolerance;
    
    std::vector<Disk<T>> disks;
    std::vector<Wall<T>> walls;   // the 4 infinite table sides by default
    std::vector<Post<T>> posts;   // fixed round obstacles (goal posts)
    CollisionEngine<T> collision_engine;

    // --- CSV Recording Variables ---
    T global_time = static_cast<T>(0.0);
    int event_counter = 0;
    std::ofstream csv_file;

    // --- In-memory event log (used by the web build) ---
    // One record per event: [global_time, x_0, y_0, vx_0, vy_0, x_1, ...].
    // Between two records every disk moves on a straight line with constant
    // friction deceleration, so the exact state at any intermediate time can be
    // reconstructed in closed form from the previous record.
    bool keep_history = false;
    std::vector<T> history;

    bool verbose = true;          // print progress to stdout
    int max_events = 1000000;     // safety cap for a single evolve() call

    void init_recording(const std::string& filename) {
        csv_file.open(filename);
        if (csv_file.is_open()) {
            csv_file << "event_id,global_time,disk_id,radius,mass,x,y,vx,vy\n";
        } else {
            std::cerr << "Warning: Could not open " << filename << " for recording.\n";
        }
    }

    void close_recording() {
        if (csv_file.is_open()) {
            csv_file.close();
        }
    }

    void record_state() {
        if (keep_history) {
            history.push_back(global_time);
            for (const auto& disk : disks) {
                history.push_back(disk.center[0]);
                history.push_back(disk.center[1]);
                history.push_back(disk.velocity[0]);
                history.push_back(disk.velocity[1]);
            }
        }
        if (!csv_file.is_open()) { event_counter++; return; }
        for (const auto& disk : disks) {
            // We use high precision to perfectly preserve the state
            csv_file << event_counter << "," 
                     << std::fixed << std::setprecision(8) << global_time << ","
                     << disk.id << "," 
                     << disk.radius << "," 
                     << disk.mass << ","
                     << disk.center[0] << "," << disk.center[1] << ","
                     << disk.velocity[0] << "," << disk.velocity[1] << "\n";
        }
        event_counter++;
    }

    // Constructor
    Table(T w = static_cast<T>(10.0), 
          T h = static_cast<T>(5.0), 
          T max_v = static_cast<T>(5.0), 
          T eps_tol = static_cast<T>(1e-12))
        : width(w), height(h), max_velocity(max_v), eps_tolerance(eps_tol),
          collision_engine(static_cast<T>(0.1), static_cast<T>(9.80665), eps_tol) 
    {
        left = -width / static_cast<T>(2.0);
        right = width / static_cast<T>(2.0);
        bottom = -height / static_cast<T>(2.0);
        top = height / static_cast<T>(2.0);

        // a, b, c representing ax + by + c = 0
        walls.push_back({"top",    {static_cast<T>(0.0), static_cast<T>(1.0), -top}});
        walls.push_back({"bottom", {static_cast<T>(0.0), static_cast<T>(1.0), -bottom}});
        walls.push_back({"left",   {static_cast<T>(1.0), static_cast<T>(0.0), -left}});
        walls.push_back({"right",  {static_cast<T>(1.0), static_cast<T>(0.0), -right}});
    }

    // Solid wall segment between two points (replaces nothing: call
    // walls.clear() first to drop the default infinite sides).
    void add_wall_segment(T x0, T y0, T x1, T y1, const std::string& key = "") {
        T a = y1 - y0, b = x0 - x1;           // normal of the direction (x1-x0, y1-y0)
        T L = std::sqrt(a*a + b*b);
        a /= L; b /= L;
        Wall<T> w{key, {a, b, -(a*x0 + b*y0)}, true, {x0, y0}, {x1, y1}};
        walls.push_back(w);
    }

    void add_post(T x, T y, T radius) {
        posts.push_back({{x, y}, radius});
    }

    void add_disk(const Disk<T>& disk) {
        disks.push_back(disk);
    }

    bool stationary_status() const {
        for (const auto& disk : disks) {
            if (std::sqrt(disk.velocity_norm_squared()) > eps_tolerance) {
                return false;
            }
        }
        return true;
    }

    T system_energy() const {
        T total_energy = static_cast<T>(0.0);
        for (const auto& disk : disks) {
            T v_sq = disk.velocity_norm_squared();
            total_energy += static_cast<T>(0.5) * disk.mass * v_sq;
        }
        return total_energy;
    }

    void kick_disk(int disk_index, T power, T angle_degrees) {
        if (disk_index < 0 || disk_index >= static_cast<int>(disks.size())) {
            throw std::out_of_range("Disk index out of range.");
        }
        
        T angle_rad = angle_degrees * (std::numbers::pi_v<T> / static_cast<T>(180.0));
        disks[disk_index].velocity[0] += max_velocity * power * std::cos(angle_rad);
        disks[disk_index].velocity[1] += max_velocity * power * std::sin(angle_rad);
        
        evolve();
    }

    std::vector<CollisionEvent<T>> compute_collisions() {
        std::vector<CollisionEvent<T>> collisions;

        // Exact pruning: under friction a disk can travel at most v^2 / (2 mu g)
        // before stopping. If two bodies are further apart than their combined
        // reach they cannot collide, so the (expensive) quartic solve is skipped.
        // Skipped pairs would have returned "no collision" anyway.
        const T a_fric = collision_engine.mu * collision_engine.g;
        const T margin = collision_engine.contact_tol;
        auto reach = [&](const Disk<T>& d) {
            return a_fric > static_cast<T>(0.0)
                ? d.velocity_norm_squared() / (static_cast<T>(2.0) * a_fric)
                : std::numeric_limits<T>::infinity();
        };

        for (size_t i = 0; i < disks.size(); ++i) {
            T v_norm = std::sqrt(disks[i].velocity_norm_squared());
            
            // Force exact zero, but DO NOT skip the loop!
            if (v_norm < eps_tolerance) {
                disks[i].velocity = {static_cast<T>(0.0), static_cast<T>(0.0)};
            }

            // Only check wall collisions if disk i is actually moving
            const T reach_i = reach(disks[i]);
            if (v_norm >= eps_tolerance) {
                for (size_t w = 0; w < walls.size(); ++w) {
                    const auto& L = walls[w].line;
                    T line_dist = std::abs(L[0]*disks[i].center[0] + L[1]*disks[i].center[1] + L[2])
                                / std::sqrt(L[0]*L[0] + L[1]*L[1]);
                    if (line_dist - disks[i].radius > reach_i + margin) continue;
                    T t = walls[w].bounded
                        ? collision_engine.collision_disk_segment(disks[i], walls[w])
                        : collision_engine.collision_disk_line(disks[i], walls[w].line);
                    collisions.push_back({t, CollisionKind::DiskWall, static_cast<int>(i), static_cast<int>(w)});
                }
                for (size_t p = 0; p < posts.size(); ++p) {
                    T gap = std::hypot(disks[i].center[0] - posts[p].center[0], disks[i].center[1] - posts[p].center[1])
                          - disks[i].radius - posts[p].radius;
                    if (gap > reach_i + margin) continue;
                    T t = collision_engine.collision_disk_post(disks[i], posts[p]);
                    collisions.push_back({t, CollisionKind::DiskPost, static_cast<int>(i), static_cast<int>(p)});
                }
            }

            // Disk-Disk collisions (j starts at i + 1 to natively prevent duplicates)
            for (size_t j = i + 1; j < disks.size(); ++j) {
                T vj_norm = std::sqrt(disks[j].velocity_norm_squared());
                
                // If BOTH disks are stationary, they cannot collide. Skip the math.
                if (v_norm < eps_tolerance && vj_norm < eps_tolerance) {
                    continue;
                }
                T gap = std::hypot(disks[i].center[0] - disks[j].center[0], disks[i].center[1] - disks[j].center[1])
                      - disks[i].radius - disks[j].radius;
                if (gap > reach_i + reach(disks[j]) + margin) continue;

                T t = collision_engine.collision_disk_disk(disks[i], disks[j]);
                collisions.push_back({t, CollisionKind::DiskDisk, static_cast<int>(i), static_cast<int>(j)});
            }
        }
        return collisions;
    }

    std::array<T, 4> particle_position(const std::array<T, 2>& P0, const std::array<T, 2>& v0, T t, T mu, T g) const {
        T x0 = P0[0], y0 = P0[1];
        T vx0 = v0[0], vy0 = v0[1];
        T v0_mag = std::sqrt(vx0*vx0 + vy0*vy0);

        if (v0_mag == static_cast<T>(0.0)) {
            return {x0, y0, static_cast<T>(0.0), static_cast<T>(0.0)};
        }

        T a = mu * g;
        if (a == static_cast<T>(0.0)) {
            return {x0 + vx0 * t, y0 + vy0 * t, vx0, vy0};
        }

        T t_stop = v0_mag / a;
        T s, speed;

        if (t <= t_stop) {
            s = v0_mag * t - static_cast<T>(0.5) * a * t * t;
            speed = v0_mag - a * t;
        } else {
            s = (v0_mag * v0_mag) / (static_cast<T>(2.0) * a);
            speed = static_cast<T>(0.0);
        }

        if (speed < eps_tolerance) speed = static_cast<T>(0.0);

        T dir_x = vx0 / v0_mag;
        T dir_y = vy0 / v0_mag;

        return {x0 + s * dir_x, y0 + s * dir_y, dir_x * speed, dir_y * speed};
    }

    void advance_system_dt(T dt) {
        for (auto& disk : disks) {
            if (std::sqrt(disk.velocity_norm_squared()) < eps_tolerance) {
                disk.velocity = {static_cast<T>(0.0), static_cast<T>(0.0)};
                continue;
            }
            auto [x, y, vx, vy] = particle_position(disk.center, disk.velocity, dt, collision_engine.mu, collision_engine.g);
            disk.center = {x, y};
            disk.velocity = {vx, vy};
        }
    }

    void print_state(const std::string& msg = "") const {
        if (!msg.empty()) std::cout << "--- " << msg << " ---\n";
        for (const auto& disk : disks) {
            std::cout << "Disk " << disk.id 
                      << " | Pos: (" << std::fixed << std::setprecision(4) << disk.center[0] << ", " << disk.center[1] << ")"
                      << " | Vel: (" << disk.velocity[0] << ", " << disk.velocity[1] << ")\n";
        }
        std::cout << "\n";
    }

    void evolve() {
        std::vector<T> energy_history;
        energy_history.push_back(system_energy());
        if (verbose) std::cout << "Initial system energy: " << energy_history.back() << "\n";

        if (verbose) print_state("Initial State");
        record_state(); // Record the exact state the moment the kick happens

        int events_this_call = 0;
        while (!stationary_status()) {
            if (++events_this_call > max_events) {
                // Should never happen in practice; guards against a pathological
                // infinite cascade freezing the caller (e.g. the browser tab).
                std::cerr << "Warning: event cap reached, stopping all disks.\n";
                for (auto& disk : disks) disk.velocity = {static_cast<T>(0.0), static_cast<T>(0.0)};
                record_state();
                break;
            }
            auto collisions = compute_collisions();
            
            T min_time = std::numeric_limits<T>::infinity();
            for (const auto& c : collisions) {
                min_time = std::min(min_time, c.time);
            }

            if (min_time == std::numeric_limits<T>::infinity()) {
                // Calculate EXACTLY how long it takes for the last moving disk to stop
                T max_t_stop = static_cast<T>(0.0);
                T a_fric = collision_engine.mu * collision_engine.g;
                if (a_fric > static_cast<T>(0.0)) {
                    for (const auto& disk : disks) {
                        T v_mag = std::sqrt(disk.velocity_norm_squared());
                        max_t_stop = std::max(max_t_stop, v_mag / a_fric);
                    }
                }
                
                advance_system_dt(max_t_stop);
                global_time += max_t_stop;
                record_state(); // Record the final resting state
                break;
            }

            advance_system_dt(min_time);
            global_time += min_time;
            
            collision_engine.resolve_collisions(collisions, disks, walls, posts);
            record_state(); // Record state exactly at this collision event
            
            energy_history.push_back(system_energy());
            if (verbose) std::cout << "System energy: " << energy_history.back() << "\n";
        }

        if (verbose) {
            print_state("Final State");
            std::cout << "All disks are stationary now.\n";
        }
    }

};