cmake_minimum_required(VERSION 3.20)
project(NeuralNetCPP CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# -O3 enables heavy compiler optimizations crucial for math/AI
add_compile_options(-Wall -Wextra -O3)

add_executable(nn main.cpp Matrix.cpp)
