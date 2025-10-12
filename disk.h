#ifndef DISK_H
#define DISK_H

#include <cmath>
#include <stdexcept>
#include <array>

using real = double;

class Disk {
public:
    Disk(real x, real y, real radius, real mass, real velocity_x = 0.0, real velocity_y = 0.0)
        : x(x), y(y), radius(radius), mass(mass), velocity_x(velocity_x), velocity_y(velocity_y) {
        if (radius <= 0 || mass <= 0) {
            throw std::invalid_argument("Radius and mass must be positive.");
        }
    }
    // Getters
    real getRadius() const { return radius; }
    real getMass() const { return mass; }
    real getVelocityX() const { return velocity_x; }
    real getVelocityY() const { return velocity_y; }
    // getter for position, return an array of two elements
    std::array<real, 2> getPosition() const { return {x, y}; }
    std::array<real, 2> getVelocity() const { return {velocity_x, velocity_y}; }
    // getter for angle
    const real getAngle() const { return std::atan2(velocity_y, velocity_x); }
    // Setters
    void setVelocity(const real vx, const real vy) { velocity_x = vx; velocity_y = vy; }
    void setPosition(const real new_x, const real new_y) { x = new_x; y = new_y; }

private:
    real x, y;
    real radius;
    real mass;
    real velocity_x, velocity_y;
};

#endif // DISK_H