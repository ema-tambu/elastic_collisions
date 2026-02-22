#include <iostream>
#include "disk.h"
#include "table.h"

void test_1() {
    /*
    Simple game that has only one disk.
    Test collisions with walls and frictional stopping.
    */

    Table<double> billiard_table(10.0, 5.0);
    const Disk<double> d1(0.2, {0.0, 0.0}, {0.0, 0.0}, 1.0);  // (radius, center, velocity, mass)
    billiard_table.add_disk(d1);
    // Kick the first disk: power 0.8, 30 degrees
    billiard_table.kick_disk(0, 1.0, 45.0);
}

void test_2() {
    /*
    Simple game that has one disk.
    Test collisions with walls and frictional stopping.
    Lighter disk, overall longer trajectory (hopefully we test bumping into each wall).
    */

    Table<double> billiard_table(10.0, 5.0);
    const Disk<double> d1(0.2, {-2.0, 1.0}, {0.0, 0.0}, 1.0);  // (radius, center, velocity, mass)
    billiard_table.add_disk(d1);

    // Kick the first disk: power 1.0, 170 degrees
    billiard_table.kick_disk(0, 1.0, 170.0);
}

void test_3() {
    /*
    Simple game that has two disks.
    Test disk-disk collisions and energy transfer.
    */

    Table<double> billiard_table(10.0, 5.0);
    const Disk<double> d1(0.2, {-1.0, 0.0}, {3.5355339059327378, 3.0355339059327373}, 1.0);  // (radius, center, velocity, mass)
    const Disk<double> d2(0.2, {0.0, 1.0}, {0.0, 0.5}, 1.0);  // (radius, center, velocity, mass)
    billiard_table.add_disk(d1);
    billiard_table.add_disk(d2);

    billiard_table.kick_disk(0, 0.0, 0.0);
}

void launch_test(const std::size_t test_number) {
    switch (test_number) {
        case 1:
            try {
                std::cout << "\n\nStarting Game 1: Single Disk Test\n" << std::endl;
                test_1();
            } catch (const std::exception& e) {
                std::cerr << "Error in Game 1: " << e.what() << "\n";
            }
            break;

        case 2:
            try {
                std::cout << "\n\nStarting Game 2: Another Single Disk Test\n" << std::endl;
                test_2();
            } catch (const std::exception& e) {
                std::cerr << "Error in Game 2: " << e.what() << "\n";
            }
            break;

        case 3:
            try {
                std::cout << "\n\nStarting Game 3: Two Disk Collision Test\n" << std::endl;
                test_3();
            } catch (const std::exception& e) {
                std::cerr << "Error in Game 3: " << e.what() << "\n";
            }
            break;

        default:
            std::cerr << "Invalid test number: " << test_number << ". Valid options are 1, 2, or 3." << std::endl;
            break;
    }
}

int main() {

    launch_test(3);

    return 0;
}