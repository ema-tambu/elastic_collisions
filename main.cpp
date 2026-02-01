#include <iostream>
#include "disk.h"
#include "table.h"

void test_1() {
    /*
    Simple game that has only one disk.
    Test collisions with walls and frictional stopping.
    */

    std::cout << "\n\nStarting Game 1: Single Disk Test\n" << std::endl;

    Table<double> billiard_table(10.0, 5.0);
    const Disk<double> d1(0.2, {0.0, 0.0}, {0.0, 0.0}, 1.0);  // (radius, center, velocity, mass)
    billiard_table.add_disk(d1);

    std::cout << "Added disk at position ("
              << billiard_table.disks[0].center.x << ", "
              << billiard_table.disks[0].center.y << ")" << std::endl;

    std::cout << "Initial System Energy: " << billiard_table.system_energy() << std::endl;

    // Kick the first disk: power 0.8, 30 degrees
    billiard_table.kick_disk(0, 1.0, 45.0);

}

void test_2() {
    /*
    Simple game that has one disk.
    Test collisions with walls and frictional stopping.
    Lighter disk, overall longer trajectory (hopefully we test bumping into each wall).
    */
    std::cout << "\n\nStarting Game 2: Another Single Disk Test\n" << std::endl;

    Table<double> billiard_table(10.0, 5.0);
    const Disk<double> d1(0.2, {-2.0, 1.0}, {0.0, 0.0}, 1.0);  // (radius, center, velocity, mass)
    billiard_table.add_disk(d1);

    std::cout << "Added disk at position ("
              << billiard_table.disks[0].center.x << ", "
              << billiard_table.disks[0].center.y << ")" << std::endl;

    std::cout << "Initial System Energy: " << billiard_table.system_energy() << std::endl;

    // Kick the first disk: power 1.0, 170 degrees
    billiard_table.kick_disk(0, 1.0, 170.0);

}

int main() {
    try {

        test_1();

        test_2();

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
    }

    return 0;
}