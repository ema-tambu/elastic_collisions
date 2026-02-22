cmake_minimum_required(VERSION 3.20)
project(elastic_collisions)

# C++20 standards
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 1. Find the pybind11 package
find_package(pybind11 REQUIRED)

# 2. Create the Python module (This is our ONLY target now!)
pybind11_add_module(billiard_sim bindings.cpp)

# INCLUDE DIRECTORIES
target_include_directories(billiard_sim PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# COMPILER WARNINGS
if(MSVC)
    target_compile_options(billiard_sim PRIVATE /W4)
else()
    target_compile_options(billiard_sim PRIVATE -Wall -Wextra -Wpedantic)
endif()