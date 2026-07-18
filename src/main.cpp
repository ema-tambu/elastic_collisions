#include "table.h"
#include "config_parser.h"
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: ./collision_engine <path_to_config.ini>\n";
        return 1;
    }

    std::string config_file = argv[1];
    INIReader config;
    if (!config.load(config_file)) {
        std::cerr << "Error: Could not load config file " << config_file << "\n";
        return 1;
    }

    std::cout << "--- Initializing Simulation from " << config_file << " ---\n";

    // 1. Setup Table & Physics
    double w = config.get_double("Table", "width", 10.0);
    double h = config.get_double("Table", "height", 5.0);
    double max_v = config.get_double("Table", "max_velocity", 5.0);
    double eps = config.get_double("Table", "eps_tolerance", 1e-12);
    
    Table<double> table(w, h, max_v, eps);
    table.collision_engine.mu = config.get_double("Physics", "mu", 0.1);
    table.collision_engine.g = config.get_double("Physics", "g", 9.80665);

    // 2. Load Output Paths
    std::string csv_out = config.get_string("Output", "csv_file", "output.csv");

    // 3. Load Disks dynamically
    int disk_idx = 0;
    while (config.has_section("Disk_" + std::to_string(disk_idx))) {
        std::string sec = "Disk_" + std::to_string(disk_idx);
        Disk<double> d;
        d.id = disk_idx;
        d.radius = config.get_double(sec, "radius", 0.2);
        d.mass = config.get_double(sec, "mass", 1.0);
        d.center = {config.get_double(sec, "x"), config.get_double(sec, "y")};
        d.velocity = {config.get_double(sec, "vx"), config.get_double(sec, "vy")};
        
        table.add_disk(d);
        disk_idx++;
    }

    // Initialize CSV before kicking
    table.init_recording(csv_out);
    table.print_state("Initial Plot");

    // 4. Execute Kicks dynamically
    int kick_idx = 0;
    while (config.has_section("Kick_" + std::to_string(kick_idx))) {
        std::string sec = "Kick_" + std::to_string(kick_idx);
        int target_disk = config.get_int(sec, "disk_id");
        double power = config.get_double(sec, "power");
        double angle = config.get_double(sec, "angle");

        std::cout << "\n>>> Executing Kick " << kick_idx 
                  << " on Disk " << target_disk 
                  << " (Power: " << power << ", Angle: " << angle << ")\n";
                  
        table.kick_disk(target_disk, power, angle);
        kick_idx++;
    }

    table.close_recording();
    return 0;
}