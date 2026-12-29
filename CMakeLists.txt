cmake_minimum_required(VERSION 3.20)

project(simba LANGUAGES CXX)

include(CTest)

add_library(simba_engine STATIC
    engine/src/simba.cpp
)
target_include_directories(simba_engine
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/engine/include>
)
target_compile_features(simba_engine PUBLIC cxx_std_17)

if(MSVC)
    target_compile_options(simba_engine PRIVATE /W4 /permissive-)
else()
    target_compile_options(simba_engine PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(BUILD_TESTING)
    add_executable(simba_engine_smoke engine/tests/smoke.cpp)
    target_link_libraries(simba_engine_smoke PRIVATE simba_engine)
    add_test(NAME simba_engine_smoke COMMAND simba_engine_smoke)
endif()
