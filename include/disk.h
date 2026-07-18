#pragma once        // It's a modern, elegant replacement for the old-school #ifndef DISK_H macro wrappers
#include <array>
#include <concepts>

// C++20 Concept: Restrict T to only floating-point types
template<typename T>
concept FloatType = std::floating_point<T>;

template <FloatType T>
struct Disk {
    int id;
    T radius;
    T mass;
    std::array<T, 2> center;
    std::array<T, 2> velocity;

    // A simple method, fully implemented in the header
    [[nodiscard]] T velocity_norm_squared() const {
        return velocity[0] * velocity[0] + velocity[1] * velocity[1];
    }
};