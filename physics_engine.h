#ifndef PHYSICS_ENGINE_H
#define PHYSICS_ENGINE_H

#include "disk.h"
#include "collision_detector.h"
#include <vector>
#include <array>

class PhysicsEngine {

private:
    real mu;     // friction coefficient
    real v_max;  // max power (initial velocity) of a kick
    real dt;     // time step for the evolution of the system
    const real g = 9.81; // gravity acceleration

    CollisionDetector Detector; // helper engine for collision detection

public:
    // constructor (mu only)
    PhysicsEngine(const real friction_coefficient)
        : mu(friction_coefficient) {
        if (mu < 0) {
            throw std::invalid_argument("Friction coefficient must be non-negative.");
        }
    }

    // Setters
    void setFrictionCoefficient(real const friction_coefficient) {
        if (friction_coefficient < 0) {
            throw std::invalid_argument("Friction coefficient must be non-negative.");
        }
        mu = friction_coefficient;
    }

    // Getters
    const real getFrictionCoefficient() const { return mu; }

    // Methods
    void set_v_max_dt(const std::array<real, 4> bounds, 
                      const std::vector<Disk>& disks) {
        /*
        * v_max should be so that a ball can cross the entire table in one shot
        * dt should be so that a ball can cross at most its own radius in one time step at max speed
        */
        
        // check if disks is empty
        if (disks.empty()) {
            throw std::invalid_argument("No disks on the table to set v_max and dt. Initialize disks first.");
        }

        auto [Xmin, Xmax, Ymin, Ymax] = bounds;
        real table_diagonal = std::sqrt((Xmax - Xmin) * (Xmax - Xmin) + (Ymax - Ymin) * (Ymax - Ymin));
        v_max = std::sqrt(2 * mu * g * table_diagonal);
        
        // get the minimum radius among all disks
        real min_r = std::numeric_limits<real>::max();
        for (const auto& d : disks) {
            if (d.getRadius() < min_r) {
                min_r = d.getRadius();
            }
        }
        // solve the equation: min_r = v_max*dt + 0.5*mu*g*dt*dt
        // 0.5*mu*g*dt^2 + v_max*dt - min_r = 0
        // using the quadratic formula
        // dt = (-v_max + sqrt(v_max^2 + 2*mu*g*min_r)) / (mu*g)
        // taking the largest root possible
        dt = 1 / (mu*g) * (-v_max + std::sqrt(v_max*v_max + 2*mu*g*min_r));

        // assert dt > 0
        if (dt <= 0) {
            throw std::runtime_error("Computed time step dt is non-positive.");
        }
    }

    // one step in time until the collision or full dt (method called by Table)
    const real step(std::vector<Disk>& disks) const {
        /*
        * This function updates the positions and velocities of all disks for a time step dt.
        * It modifies the disks in the provided vector `disks`.
        * It returns the time step dt_effective: 
        *       if no collisions => dt_effective = dt.
        *       otherwise dt_effective < dt (the time at which the first collision occurs).
        */

        // backup copy of the disks
        std::vector<Disk> temp_disks = disks;   // copy constructor of disks

        // assume no collisions at first
        bool collisions = false; 

        // assume we can proceed with the full time step dt
        real dt_effective = dt;
        
        // try a free step dt (no obstacles or walls)
        free_step_dt(temp_disks, dt);
        
        // check for collisions
        collisions = Detector.find_collisions(temp_disks); //this updates the boolean variable
        if (collisions) {
            // get the time in which the first collision happened
            dt_effective = Detector.get_time_to_collision();

            // restore the disks to the original state
            temp_disks = disks;
            
            // do a free step until the time of collision
            free_step_dt(temp_disks, dt_effective);

            // invert the velocities of the disks involved in the collision
            Detector.resolve_collisions(temp_disks);
        }
        // finally update the original disks to the new state
        disks = temp_disks; // table will have the updated disks

        return dt_effective;

    }

    // "fake" attempt step of a time dt_free with no obstacles (only friction)
    void free_step_dt(std::vector<Disk>& disks,
                      real dt_free) const {
        /*
        * This function updates the positions and velocities of all disks for a time step dt_free,
        * considering the effect of friction only (no collisions), as if there were no obstacles.
        * It modifies the disks in the provided vector `disks`.
        */

        // update positions and velocities of all disks for a time step dt_free
        for (auto& d : disks) {
            auto [vx, vy] = d.getVelocity();
            auto [x, y] = d.getPosition();

            // we do all the computations in 1D and then we project back again in x and y at the end
            real v = std::sqrt(vx*vx + vy*vy);  // >=0

            // check if the disk is already stationary
            if (v < std::numeric_limits<real>::epsilon()) {
                d.setVelocity(0.0, 0.0);
                continue; // skip to the next disk
            }
            // velocity after the time step dt_free
            real vf = v - mu * g * dt_free;  // here we hardcode the - sign of friction since we're working in 1D

            real t_stop = 0.0;
            if (vf < 0){
                // find the time at which the disk stops
                t_stop = v / (mu * g);
                vf = 0.0;
            } else {
                t_stop = dt_free;    // disk does not stop within dt_free (OK)
            }
            // displacement in the direction of motion (1D)
            real DX = v * t_stop - 0.5 * mu * g * t_stop * t_stop;
            // update velocity
            d.setVelocity(vf * std::cos(d.getAngle()), vf * std::sin(d.getAngle()));
            // update position
            d.setPosition(x + DX * std::cos(d.getAngle()), y + DX * std::sin(d.getAngle()));
        }
    } // end of proceed_step_dt

};

#endif // PHYSICS_ENGINE_H