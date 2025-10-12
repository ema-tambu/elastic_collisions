#ifndef TABLE_H
#define TABLE_H

#include <stdexcept>
#include <vector>
#include <cmath>
#include <limits>
#include <unordered_map>
#include "disk.h"
#include "physics_engine.h"

using real = double;

class Table {

private:

    // bounding box of the table
    std::array<real, 4> bounds = {0.0, 1.0, 0.0, 1.0}; // {Xmin, Xmax, Ymin, Ymax}
    std::vector<Disk> disks;    // disks on the table

    // physics engine
    PhysicsEngine engine;

    // helper structure to hold frame data for history
    struct Frame {
        // positions of the disks and time are sufficient for rendering
        real time;
        std::vector<std::array<real, 2>> positions; // positions of all disks at this time
        Frame(real time, std::vector<Disk> disks) : time(time) {
            for (const auto& d : disks) {
                positions.push_back(d.getPosition());
            }
        }
    };  // end of helper struct Frame

public:
    // constructor
    Table(const std::array<real, 4> bounds = {0.0, 1.0, 0.0, 1.0},
          const real friction_coefficient = 0.1) : 
          bounds(bounds),
          engine(friction_coefficient)
    {
        auto [Xmin, Xmax, Ymin, Ymax] = bounds;
        if (Xmin >= Xmax || Ymin >= Ymax) {
            throw std::invalid_argument("Invalid table dimensions.");
        }
    }

    // this function becomes private after testing - we specify a set of disks at construction
    void addDisk(const Disk& disk) {
        auto [x, y] = disk.getPosition();
        real r = disk.getRadius();
        // Check if disk is within table bounds
        auto [Xmin, Xmax, Ymin, Ymax] = bounds;
        if (x - r < Xmin || x + r > Xmax || y - r < Ymin || y + r > Ymax) {
            throw std::invalid_argument("Disk is out of table bounds.");
        }
        // Check for overlap with existing disks
        for (const auto& d : disks) {
            auto [dx, dy] = d.getPosition();
            real distance = std::sqrt((x - dx) * (x - dx) + (y - dy) * (y - dy));
            if (distance < r + d.getRadius()) {
                throw std::invalid_argument("Disk overlaps with an existing disk.");
            }
        }
        // checks pass, add the disk
        disks.push_back(disk);
    }

    // checks end of system evolution
    bool stationary_status() const {
        for (const auto& d : disks) {
            if (std::abs(d.getVelocityX()) > std::numeric_limits<real>::epsilon() ||
                std::abs(d.getVelocityY()) > std::numeric_limits<real>::epsilon()) {
                return false; // At least one disk is moving
            }
        }
        return true; // All disks are stationary
    }

    void kickDisk(size_t index, real power, real angle) {
        // verify stationary status
        if (!stationary_status()) {
            throw std::runtime_error("All disks must be stationary before kicking.");
        }
        // validate index
        if (index >= disks.size()) {
            throw std::out_of_range("Disk index is out of range.");
        }
        // validate power
        if (power <= 0) {
            throw std::invalid_argument("Power must be non-negative.");
        }
        if (power > 1.0) {
            throw std::invalid_argument("Power must not exceed 1.0.");
        }
        // validate angle
        if (angle < 0 || angle >= 360) {
            throw std::invalid_argument("Angle must be in [0, 360) degrees.");
        }
        // Convert angle to radians
        real angle_rad = angle * M_PI / 180.0;
        // Calculate velocity components
        real vx = power * std::cos(angle_rad);
        real vy = power * std::sin(angle_rad);
        // Set disk velocity
        disks[index].setVelocity(vx, vy);
        // start system evolution
        evolve();
    }

    // evolve the system 
    std::vector<Frame> evolve() {
        /*
        * This function evolves the system over time by repeatedly calling a step
        * from the physics_engine until stationary status is reached.
        * It returns a history of the system states (positions of disks and time).
        * The history can be used for rendering or analysis.
        */

        // initialize engine (also checks initialization of disks)
        engine.set_v_max_dt(bounds, disks);

        // - initialize history data structure
        std::vector<Frame> history;

        // - initialize time = 0
        real time = 0.0;

        // do until stationary status is reached
        while (!stationary_status()) {

            real dt = engine.step(disks); // this modifies the disks in place

            // - save in some history file the positions and time of the system
            history.emplace_back(time, disks);

            // - increment time by dt
            time += dt;
        
        }   // end of while loop
        return history;
    }

};  // end of class Table

#endif // TABLE_H