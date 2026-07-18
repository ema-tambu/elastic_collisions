#ifndef DISK_H
#define DISK_H

#include <cmath>
#include <concepts>
#include <iostream>
#include <limits>

using Real = double; // Default precision type
constexpr Real epsTol = 1e-12;

// Lightweight 2D Vector Struct
template <std::floating_point T>
struct Vec2 {
    T x{0.0};
    T y{0.0};

    // Constructor
    Vec2(T x_in = 0.0, T y_in = 0.0) : x(x_in), y(y_in) {}

    [[nodiscard]] T norm() const noexcept {
        return std::hypot(x, y);
    }

    // Operator overloading
    friend Vec2 operator+(Vec2 lhs, Vec2 rhs) { return {lhs.x + rhs.x, lhs.y + rhs.y}; }
    friend Vec2 operator-(Vec2 lhs, Vec2 rhs) { return {lhs.x - rhs.x, lhs.y - rhs.y}; }
    friend Vec2 operator*(Vec2 v, T s) { return {v.x * s, v.y * s}; }
    friend Vec2 operator-(Vec2 v) { return {-v.x, -v.y}; } // Unary minus
};

// Disk Class
template <std::floating_point T = Real>
struct Disk {
    T radius{1.0};
    Vec2<T> center{0.0, 0.0};
    Vec2<T> velocity{0.0, 0.0};
    T mass{1.0};

    // Constructors
    Disk() = default;
    Disk(T r, Vec2<T> c, Vec2<T> v = {0,0}, T m = 1.0) 
        : radius(r), center(c), velocity(v), mass(m) {}

    [[nodiscard]] T velocity_norm() const noexcept {
        return velocity.norm();
    }
};

#endif // DISK_H