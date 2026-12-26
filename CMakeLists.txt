cmake_minimum_required(VERSION 3.16)
project(snake LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)

set(RAYLIB_DIR "${CMAKE_SOURCE_DIR}/third_party/raylib-5.5_linux_amd64")

add_executable(snake
    src/main.cpp
    src/game.cpp
    src/solver.cpp
    src/net.cpp
    src/trainer.cpp
    src/view.cpp
)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(snake PRIVATE
        $<$<CONFIG:Release>:-O3 -march=native -DNDEBUG>
    )
endif()

target_include_directories(snake PRIVATE "${RAYLIB_DIR}/include")
target_link_libraries(snake PRIVATE
    "${RAYLIB_DIR}/lib/libraylib.a"
    Threads::Threads
    m
    dl
    rt
)
