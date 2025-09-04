cmake_minimum_required(VERSION 3.26)
project(Sperem)

set(CMAKE_CXX_STANDARD 11)

add_executable(Sperem main.cpp
        dense_matrix.cpp
        matrix_assemble.cpp
        matrix_diff.cpp
        matrix_split.cpp)
