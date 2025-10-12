#ifndef COLLISION_DETECTOR_H
#define COLLISION_DETECTOR_H

#include "disk.h"
#include <vector>
#include <cmath>
#include <assert.h>

class CollisionDetector {
private:
    real time_to_collision = std::numeric_limits<real>::infinity();
    real mu; // friction coefficient
    real g = 9.81; // gravity acceleration


    std::vector<std::pair<int, int>> colliding_disk_pairs; // pairs of indices of disks that will collide
    std::vector<int> colliding_wall_disks; // indices of disks that will collide with walls

    void reset() {
        time_to_collision = std::numeric_limits<real>::infinity();
        colliding_disk_pairs.clear();
        colliding_wall_disks.clear();
    }

    std::array<real, 4> bounds; // {Xmin, Xmax, Ymin, Ymax}


    real wallCollisions(const Disk& d) const{
        auto [x, y] = d.getPosition();
        auto [vx, vy] = d.getVelocity();
        real r = d.getRadius();
        real alpha = d.getAngle();
        real v = std::sqrt(vx*vx + vy*vy); // speed, >=0

        real collision_time = std::numeric_limits<real>::infinity();

        // if \alpha \in [0, pi/2) check collision with right and top walls
        if (alpha >= 0 && alpha < M_PI_2) {
            real t_right = collisionRightWall(d);
            real t_top = collisionTopWall(d);
            collision_time = std::min(collision_time, std::min(t_right, t_top));
        }
        // if \alpha \in [pi/2, pi) check collision with left and top walls
        else if (alpha >= M_PI_2 && alpha < M_PI) {
            real t_left = collisionLeftWall(d);
            real t_top = collisionTopWall(d);
            collision_time = std::min(collision_time, std::min(t_left, t_top));
        }
        // if \alpha \in [pi, 3pi/2) check collision with left and bottom walls
        else if (alpha >= M_PI && alpha < 3 * M_PI_2) {
            real t_left = collisionLeftWall(d);
            real t_bottom = collisionBottomWall(d);
            collision_time = std::min(collision_time, std::min(t_left, t_bottom));
        }
        // if \alpha \in [3pi/2, 2pi) check collision with right and bottom walls
        else if (alpha >= 3 * M_PI_2 && alpha < 2 * M_PI) {
            real t_right = collisionRightWall(d);
            real t_bottom = collisionBottomWall(d);
            collision_time = std::min(collision_time, std::min(t_right, t_bottom));
        }

        return collision_time;
    }

    real collisionLeftWall(real alpha, real x, real r, real v) const {
        // subtract pi/2 from alpha until it is in the range (0, pi/2)
        while (alpha > M_PI_2) {
            alpha -= M_PI_2;
        }

        real L = x - r - bounds[0]; // distance from left wall
        L /= std::cos(alpha); // distance along the velocity direction

        real a = -mu * g; // acceleration due to friction, negative
        // compute collision time
        real t = (v + std::sqrt(v*v - 2*a*L)) / (a);
        return t;
    }
    real collisionRightWall(real alpha, real x, real r, real v) const {
        

public:
    CollisionDetector() = default;

    // Setter for bounds
    void setBounds(const std::array<real, 4>& b) {
        bounds = b;
    }

    const bool find_collisions(const std::vector<Disk>& disks) const {
        /*
        * This function checks for collisions disk-disk and disk-wall.
        * It returns true if any collision is detected, false otherwise.
        * It also sets internal state to record the time to the first collision.
        */

        /*
        * There is an unfortunate case in which a disk is in an illegal position
        * and its final velocity is exactly 0 (or machine close).
        * In this case we should retrieve the initial velocity to determine
        * the direction of motion and the time of collision. I hope this never happens.
        */

        // 1) check illegal positions of disks and walls




        return time_to_collision < std::numeric_limits<real>::infinity();
    }

};

#endif // COLLISION_DETECTOR_H