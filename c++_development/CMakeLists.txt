cmake_minimum_required(VERSION 3.20)
project(elastic_collisions)

# C++20 standards
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(elastic_collisions
        main.cpp
        table.h
        disk.h
        collision_engine.h
)

# INCLUDE DIRECTORIES
target_include_directories(elastic_collisions PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# COMPILER WARNINGS
if(MSVC)
    target_compile_options(elastic_collisions PRIVATE /W4)
else()
    target_compile_options(elastic_collisions PRIVATE -Wall -Wextra -Wpedantic)
endif()