cmake_minimum_required(VERSION 3.22.1)
project(acige_hw LANGUAGES CXX)

add_library(acige_hw SHARED acige_hw.cpp)
target_compile_features(acige_hw PRIVATE cxx_std_17)
target_compile_options(acige_hw PRIVATE -Wall -Wextra -Wno-unused-parameter)

find_library(log-lib log)
target_link_libraries(acige_hw PRIVATE ${log-lib} dl)
