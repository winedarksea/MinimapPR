# Host tests for how a node keeps, retries and discards audio when its uplink
# fails: the shared NodeRunner policy with a scripted uplink, then each real
# publisher (Pico CYW43, ESP32-S3 sockets, ESP32-C5 bridge) on a fake network.
# Not wired into the firmware CMakeLists; plain host toolchain:
#
#   cmake -S . -B build && cmake --build build && ctest --test-dir build
#
cmake_minimum_required(VERSION 3.16)
project(mmpr_uplink_failure_host_tests CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)
enable_testing()

set(MMPR_LIB_DIR ${CMAKE_CURRENT_LIST_DIR}/../../..)
set(MMPR_RUNTIME_DIR ${MMPR_LIB_DIR}/minimap_node_runtime)

function(mmpr_uplink_host_test name)
    add_executable(${name} ${name}.cpp ${ARGN}
            ${MMPR_RUNTIME_DIR}/src/NodeRunner.cpp
            ${MMPR_RUNTIME_DIR}/src/NodeClock.cpp
            ${MMPR_RUNTIME_DIR}/src/NodeProtocol.cpp
            ${MMPR_RUNTIME_DIR}/src/Base64.cpp)
    # pico/time.h and newlib malloc.h come from the tetra node's host stubs.
    target_include_directories(${name} PRIVATE
            ${CMAKE_CURRENT_LIST_DIR}
            ${CMAKE_CURRENT_LIST_DIR}/stubs
            ${MMPR_LIB_DIR}/../nodes/sirith_tetrahedral/tests/host/stubs
            ${MMPR_RUNTIME_DIR}/include)
    target_link_libraries(${name} PRIVATE Threads::Threads)
    target_compile_options(${name} PRIVATE -Wall -Wextra)
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES TIMEOUT 60)
endfunction()

mmpr_uplink_host_test(test_runner_uplink_outages)

mmpr_uplink_host_test(test_cyw43_publisher_failures
        ${MMPR_LIB_DIR}/minimap_transport_cyw43/src/HttpFramePublisher.cpp)
target_include_directories(test_cyw43_publisher_failures PRIVATE
        ${MMPR_LIB_DIR}/minimap_transport_cyw43/include)

mmpr_uplink_host_test(test_esp_wifi_publisher_failures
        ${MMPR_LIB_DIR}/minimap_transport_esp_wifi/src/EspHttpFramePublisher.cpp)
target_include_directories(test_esp_wifi_publisher_failures PRIVATE
        ${MMPR_LIB_DIR}/minimap_transport_esp_wifi/include)

mmpr_uplink_host_test(test_espc5_publisher_failures
        ${MMPR_LIB_DIR}/minimap_transport_espc5/src/EspC5Publisher.cpp
        ${MMPR_LIB_DIR}/minimap_transport_espc5/src/EspC5Frame.cpp)
target_include_directories(test_espc5_publisher_failures PRIVATE
        ${MMPR_LIB_DIR}/minimap_transport_espc5/include)
