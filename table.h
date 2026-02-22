#ifndef TABLE_H
#define TABLE_H

#include <vector>
#include <map>
#include <string>
#include <array>
#include <cmath>
#include <stdexcept>
#include <numeric>   // for std::accumulate
#include <numbers>   // for std::numbers::pi
#include <optional>  // for std::optional
#include <limits>    // for infinity
#include <algorithm> // for std::min_element
#include <iomanip>
#include "disk.h"
#include "collision_engine.h"


// Structure to hold a single disk's data at a specific moment
struct DiskState {
    std::vector<double> pos;
    std::vector<double> vel;
};

// Structure to hold the entire table's state at a single step
struct StepState {
    int step;
    double energy;
    std::vector<DiskState> disks;
};


template <std::floating_point T = Real>
struct Table {
    T width{10.0};
    T height{5.0};
    T max_velocity{5.0};
    T eps_tolerance{epsTol};

    T left = -width / 2.0;
    T right = width / 2.0;
    T bottom = -height / 2.0;
    T top = height / 2.0;

    std::vector<Disk<T>> disks{};

    std::map<std::string, std::array<T, 3>> wall_lines;

    CollisionEngine collision_engine{};

    // Constructor: Initializes dimensions and updates the wall map
    explicit Table(T w = 10.0, T h = 5.0) : width(w), height(h) {
        left = -width / 2.0;
        right = width / 2.0;
        bottom = -height / 2.0;
        top = height / 2.0;

        wall_lines = {
            {"top",    {0.0, 1.0, -top}},
            {"bottom", {0.0, 1.0, -bottom}},
            {"left",   {1.0, 0.0, -left}},
            {"right",  {1.0, 0.0, -right}}
        };
    }

    void add_disk(const Disk<T>& disk) {
        disks.push_back(disk);
    }

    [[nodiscard]] bool stationary_status() const noexcept {
        for (const auto& disk : disks) {
            if (disk.velocity_norm() > eps_tolerance) return false;
        }
        return true;
    }

    [[nodiscard]] T system_energy() const noexcept {
        return std::accumulate(disks.begin(), disks.end(), T{0.0},
            [](T sum, const Disk<T>& d) {
                T v = d.velocity_norm();
                return sum + 0.5 * d.mass * v * v;
            });
    }

    // void kick_disk(size_t disk_index, T power, T angle_deg) {
    std::vector<StepState> kick_disk(size_t disk_index, T power, T angle_deg) {
        if (disk_index >= disks.size()) {
            throw std::out_of_range("Disk index out of range.");
        }
        if (power < 0.0 || power > 1.0) {
            throw std::invalid_argument("Power must be between 0 and 1.");
        }

        T angle_rad = angle_deg * (std::numbers::pi_v<T> / 180.0);

        disks[disk_index].velocity.x += max_velocity * power * std::cos(angle_rad);
        disks[disk_index].velocity.y += max_velocity * power * std::sin(angle_rad);

        // std::cout << "disk velocity after kicking "
        //           << disks[disk_index].velocity.x << ", "
        //           << disks[disk_index].velocity.y << std::endl;
        //
        // std::cout << "evolving system " << std::endl;

        return evolve();
    }

    [[nodiscard]] std::vector<CollisionRecord<T>> compute_collisions() {
        std::vector<CollisionRecord<T>> events;

        for (size_t i = 0; i < disks.size(); ++i) {
            if (disks[i].velocity_norm() < eps_tolerance) {
                disks[i].velocity = {0.0, 0.0};
            } else {
                // Wall Collisions
                for (const auto& [name, line_coeffs] : wall_lines) {
                    T t = collision_engine.collision_disk_line(disks[i], line_coeffs);
                    if (t != std::numeric_limits<T>::infinity()) {
                        events.push_back({t, i, std::nullopt, name});
                    }
                }
            }

            // Disk-Disk Collisions
            for (size_t j = i + 1; j < disks.size(); ++j) {
                if (disks[i].velocity_norm() < eps_tolerance &&
                    disks[j].velocity_norm() < eps_tolerance) {
                    continue;
                }

                T t = collision_engine.collision_disk_disk(disks[i], disks[j]);
                if (t != std::numeric_limits<T>::infinity()) {
                    events.push_back({t, i, j, std::nullopt});
                }
            }
        }
        return events;
    }

    void advance_system_dt(T dt) {
        for (auto& disk : disks) {
            if (disk.velocity_norm() < eps_tolerance) {
                disk.velocity = {0.0, 0.0};
                continue;
            }

            auto [new_pos, new_vel] = particle_position(
                disk.center,
                disk.velocity,
                dt,
                static_cast<T>(collision_engine.mu),
                static_cast<T>(collision_engine.g)
            );

            disk.center = new_pos;
            disk.velocity = new_vel;
        }
    }

    std::vector<StepState> evolve() {

        std::vector<StepState> history; // To store the state of the system at each step

        std::vector<T> energy;
        energy.push_back(system_energy());

        std::size_t step = 0;

        // print system status at the beginning of the evolve process
        // _print_system_status(energy, 0);
        _save_system_status(history, energy, 0);

        while (!stationary_status()) {

            energy.push_back(system_energy());
            // std::cout << "step" << step << ", sys energy = " << energy.back() << std::endl;

            auto collisions = compute_collisions();
            T min_time = std::numeric_limits<T>::infinity();
            std::cout << "step " << step << ", num collisions = " << collisions.size() << std::endl;
            std::cout << "Collisions found at times: ";
            for (const auto& event : collisions) {
                std::cout << event.time << " ";
            }
            std::cout << std::endl;

            if (!collisions.empty()) {
                auto min_it = std::min_element(collisions.begin(), collisions.end(),
                    [](const auto& a, const auto& b) {
                        return a.time < b.time;
                    });
                min_time = min_it->time;
            }

            std::cout << "Minimum collision time: " << min_time << std::endl;

            if (min_time == std::numeric_limits<T>::infinity()) {
                advance_system_dt(1000.0);
                // _print_system_status(energy, step + 1);
                    _save_system_status(history, energy, step + 1);
                break;
            }

            advance_system_dt(min_time);
            collision_engine.resolve_collisions(collisions, disks, wall_lines);

            // _print_system_status(energy, step + 1);
            _save_system_status(history, energy, step + 1);

            step++;
        }

        std::cout << "All disks are stationary now.\n";

        return history;
    }

private:
    [[nodiscard]] std::pair<Vec2<T>, Vec2<T>> particle_position(
        Vec2<T> P0, Vec2<T> v0, T t, T mu, T g) const {

        T v0_mag = v0.norm();

        if (v0_mag <= eps_tolerance) {
            return {P0, {0.0, 0.0}};
        }

        T a = mu * g;

        if (a <= eps_tolerance) {
            Vec2<T> displacement = v0 * t;
            return {P0 + displacement, v0};
        }

        T t_stop = v0_mag / a;
        T s;
        T speed;

        if (t <= t_stop) {
            s = v0_mag * t - 0.5 * a * t * t;
            speed = v0_mag - a * t;
        } else {
            s = (v0_mag * v0_mag) / (2.0 * a);
            speed = 0.0;
        }

        if (speed < eps_tolerance) speed = 0.0;

        T inv_mag = 1.0 / v0_mag;
        Vec2<T> direction = v0 * inv_mag;

        Vec2<T> displacement = direction * s;
        Vec2<T> final_pos = P0 + displacement;
        Vec2<T> final_vel = direction * speed;

        return {final_pos, final_vel};
    }

    void _save_system_status(auto& history, const std::vector<T>& energy, const size_t step) const {
        std::cout << std::scientific << std::setprecision(13);
        std::cout << "\nglobal_status = {" << "\n";
        std::cout << "\t'step': " << step << ",\n";
        std::cout << "\t'energy': " << energy.back() << ",\n";
        for (size_t i = 0; i < disks.size(); ++i) {
            std::cout << "\t'disk_" << i << "_pos': [" << disks[i].center.x << ", " << disks[i].center.y << "], " << "\n";
            std::cout << "\t'disk_" << i << "_vel': [" << disks[i].velocity.x << ", " << disks[i].velocity.y << "], " << "\n";
        }
        std::cout << "}" << std::endl;

        StepState current_state;
        current_state.step = step;
        current_state.energy = energy.back();
        for (const auto& disk : disks) {
            DiskState disk_state;
            disk_state.pos = {disk.center.x, disk.center.y};
            disk_state.vel = {disk.velocity.x, disk.velocity.y};
            current_state.disks.push_back(disk_state);
        }
        history.push_back(current_state);
    }

};

#endif // TABLE_H
