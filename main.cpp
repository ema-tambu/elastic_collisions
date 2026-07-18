#include <iostream>
#include "disk.h"
#include "table.h"

void game_1() {
    /*
    Simple game that has only one disk.
    Test collisions with walls and frictional stopping.
    */

    std::cout << "Starting Game 1: Single Disk Test\n" << std::endl;

    Table<double> billiard_table(10.0, 5.0); 
    Disk<double> d1(0.5, {0.0, 0.0}, {0.0, 0.0}, 1.0);  // (radius, center, velocity, mass)
    billiard_table.add_disk(d1);

    std::cout << "Added disk at position (" 
              << billiard_table.disks[0].center.x << ", " 
              << billiard_table.disks[0].center.y << ")" << std::endl;
    
    std::cout << "Initial System Energy: " << billiard_table.system_energy() << std::endl;

    // Kick the first disk: power 0.8, 30 degrees
    billiard_table.kick_disk(0, 0.8, 30.0);

    std::cout << "Energy after kick: " << billiard_table.system_energy() << std::endl;
    
    // Let physics happen
    billiard_table.evolve();
}

int main() {
   try {
        // Use constructor syntax
        Table<double> billiard_table(10.0, 5.0); 

        // Use constructor syntax for Disk
        Disk<double> d1(0.5, {0.0, 0.0}, {0.0, 0.0}, 1.0);
        billiard_table.add_disk(d1);

        std::cout << "Added disk at position (" 
                  << billiard_table.disks[0].center.x << ", " 
                  << billiard_table.disks[0].center.y << ")\n";
        
        std::cout << "Initial Energy: " << billiard_table.system_energy() << "\n";

        // Kick the first disk: power 0.8, 30 degrees
        billiard_table.kick_disk(0, 0.8, 30.0);

        std::cout << "Energy after kick: " << billiard_table.system_energy() << "\n";
        
        // Let physics happen
        billiard_table.evolve();

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
    }

    return 0;
}