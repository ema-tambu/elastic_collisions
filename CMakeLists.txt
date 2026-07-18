cmake_minimum_required(VERSION 3.15)
project(CollisionSolver LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")

add_executable(collision_engine src/main.cpp)

# Link Eigen library
target_include_directories(collision_engine PRIVATE 
    ${CMAKE_SOURCE_DIR}/include 
    ${CMAKE_SOURCE_DIR}/external
)
