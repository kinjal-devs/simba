cmake_minimum_required(VERSION 3.20)

project(simba LANGUAGES CXX)

include(CTest)

add_library(simba_engine STATIC engine/src/simba.cpp engine/src/runtime.cpp)
target_include_directories(simba_engine PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/engine/include>)
target_compile_features(simba_engine PUBLIC cxx_std_17)

add_executable(simba-generate engine/src/main.cpp)
target_link_libraries(simba-generate PRIVATE simba_engine)
add_executable(simba-logits engine/src/logits.cpp)
target_link_libraries(simba-logits PRIVATE simba_engine)
add_executable(simba-tokenizer engine/src/tokenizer.cpp)
target_link_libraries(simba-tokenizer PRIVATE simba_engine)

if(MSVC)
    target_compile_options(simba_engine PRIVATE /W4 /permissive-)
else()
    target_compile_options(simba_engine PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(BUILD_TESTING)
    add_executable(simba_engine_smoke engine/tests/smoke.cpp)
    target_link_libraries(simba_engine_smoke PRIVATE simba_engine)
    add_test(NAME simba_engine_smoke COMMAND simba_engine_smoke)
    add_executable(simba_runtime_smoke engine/tests/runtime_smoke.cpp)
    target_link_libraries(simba_runtime_smoke PRIVATE simba_engine)
    if(EXISTS "${CMAKE_BINARY_DIR}/tiny.simba")
        add_test(NAME simba_runtime_smoke COMMAND simba_runtime_smoke "${CMAKE_BINARY_DIR}/tiny.simba")
    endif()
endif()
