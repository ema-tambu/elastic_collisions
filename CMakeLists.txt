cmake_minimum_required(VERSION 4.1)
project(elastic_collisions)

set(CMAKE_CXX_STANDARD 26)

add_executable(elastic_collisions main.cpp
        table.h
        disk.h
        collision_engine.h)
