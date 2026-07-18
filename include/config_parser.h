#pragma once

#include <string>
#include <unordered_map>
#include <fstream>
#include <algorithm>
#include <iostream>

class INIReader {
private:
    std::unordered_map<std::string, std::unordered_map<std::string, std::string>> data;

    // Helper to trim whitespace
    std::string trim(const std::string& str) {
        size_t first = str.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) return "";
        size_t last = str.find_last_not_of(" \t\r\n");
        return str.substr(first, (last - first + 1));
    }

public:
    bool load(const std::string& filename) {
        std::ifstream file(filename);
        if (!file.is_open()) return false;

        std::string line, current_section;
        while (std::getline(file, line)) {
            line = trim(line);
            if (line.empty() || line[0] == ';' || line[0] == '#') continue;

            if (line[0] == '[' && line.back() == ']') {
                current_section = line.substr(1, line.size() - 2);
            } else {
                size_t pos = line.find('=');
                if (pos != std::string::npos) {
                    std::string key = trim(line.substr(0, pos));
                    std::string val = trim(line.substr(pos + 1));
                    data[current_section][key] = val;
                }
            }
        }
        return true;
    }

    double get_double(const std::string& section, const std::string& key, double def = 0.0) const {
        if (data.count(section) && data.at(section).count(key)) {
            return std::stod(data.at(section).at(key));
        }
        return def;
    }

    int get_int(const std::string& section, const std::string& key, int def = 0) const {
        if (data.count(section) && data.at(section).count(key)) {
            return std::stoi(data.at(section).at(key));
        }
        return def;
    }

    std::string get_string(const std::string& section, const std::string& key, const std::string& def = "") const {
        if (data.count(section) && data.at(section).count(key)) {
            return data.at(section).at(key);
        }
        return def;
    }

    bool has_section(const std::string& section) const {
        return data.count(section) > 0;
    }
};