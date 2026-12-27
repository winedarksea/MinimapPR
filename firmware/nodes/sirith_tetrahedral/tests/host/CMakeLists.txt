# Standalone host test build for the pico-free clock holdover models.
# This is deliberately NOT wired into the firmware CMakeLists — it uses a plain
# host toolchain so the models can be unit-tested off-target.
#
#   cmake -S . -B build && cmake --build build && ctest --test-dir build
#
cmake_minimum_required(VERSION 3.16)
project(mmpr_clock_holdover_host_tests CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

enable_testing()

add_executable(test_clock_holdover_model test_clock_holdover_model.cpp)
target_include_directories(test_clock_holdover_model PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../../lib/minimap_node_runtime/include)
if (NOT MSVC)
  target_compile_options(test_clock_holdover_model PRIVATE -Wall -Wextra)
endif()

add_test(NAME clock_holdover_model COMMAND test_clock_holdover_model)

add_executable(test_audio_transport_qos test_audio_transport_qos.cpp)
target_include_directories(test_audio_transport_qos PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../../lib/minimap_node_runtime/include)
if (NOT MSVC)
  target_compile_options(test_audio_transport_qos PRIVATE -Wall -Wextra)
endif()
add_test(NAME audio_transport_qos COMMAND test_audio_transport_qos)

add_executable(test_pcm_sample_format test_pcm_sample_format.cpp)
target_include_directories(test_pcm_sample_format PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../../lib/minimap_node_runtime/include)
if (NOT MSVC)
  target_compile_options(test_pcm_sample_format PRIVATE -Wall -Wextra)
endif()
add_test(NAME pcm_sample_format COMMAND test_pcm_sample_format)

# NodeRunner + NodeClock compiled for the host; stubs/ stands in for pico/time.h
# and newlib <malloc.h> (PlatformTime.h's non-ESP branch).
set(MMPR_RUNTIME_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../../lib/minimap_node_runtime)
add_executable(test_node_runner_wire_bytes
        test_node_runner_wire_bytes.cpp
        ${MMPR_RUNTIME_DIR}/src/NodeRunner.cpp
        ${MMPR_RUNTIME_DIR}/src/NodeClock.cpp)
target_include_directories(test_node_runner_wire_bytes PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/stubs
        ${MMPR_RUNTIME_DIR}/include)
if (NOT MSVC)
  target_compile_options(test_node_runner_wire_bytes PRIVATE -Wall -Wextra)
endif()
add_test(NAME node_runner_wire_bytes COMMAND test_node_runner_wire_bytes)

add_executable(test_node_clock_ntp_sanity
        test_node_clock_ntp_sanity.cpp
        ${MMPR_RUNTIME_DIR}/src/NodeClock.cpp)
target_include_directories(test_node_clock_ntp_sanity PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/stubs
        ${MMPR_RUNTIME_DIR}/include)
if (NOT MSVC)
  target_compile_options(test_node_clock_ntp_sanity PRIVATE -Wall -Wextra)
endif()
add_test(NAME node_clock_ntp_sanity COMMAND test_node_clock_ntp_sanity)

add_executable(test_nmea_sentence_parse
  test_nmea_sentence_parse.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../../lib/minimap_node_runtime/src/NmeaSentenceParse.cpp)
target_include_directories(test_nmea_sentence_parse PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../../lib/minimap_node_runtime/include)
if (NOT MSVC)
  target_compile_options(test_nmea_sentence_parse PRIVATE -Wall -Wextra)
endif()
add_test(NAME nmea_sentence_parse COMMAND test_nmea_sentence_parse)

add_executable(test_gps_baud_scan_schedule test_gps_baud_scan_schedule.cpp)
target_include_directories(test_gps_baud_scan_schedule PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../../../lib/minimap_node_runtime/include)
if (NOT MSVC)
  target_compile_options(test_gps_baud_scan_schedule PRIVATE -Wall -Wextra)
endif()
add_test(NAME gps_baud_scan_schedule COMMAND test_gps_baud_scan_schedule)

# MMB3 sections 0x0040/0x0080: re-encodes the shared parity fixture at the repo
# root. Regenerate after an intended wire change with
#   test_node_protocol_sections --write <repo>/tests/fixtures/mmb3_frame_section_parity_cases.json
set(MMPR_REPO_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../../../..)
add_executable(test_node_protocol_sections
        test_node_protocol_sections.cpp
        ${MMPR_RUNTIME_DIR}/src/NodeProtocol.cpp
        ${MMPR_RUNTIME_DIR}/src/Base64.cpp)
target_include_directories(test_node_protocol_sections PRIVATE ${MMPR_RUNTIME_DIR}/include)
target_compile_definitions(test_node_protocol_sections PRIVATE
        MMPR_SECTION_PARITY_FIXTURE="${MMPR_REPO_ROOT}/tests/fixtures/mmb3_frame_section_parity_cases.json")
if (NOT MSVC)
  target_compile_options(test_node_protocol_sections PRIVATE -Wall -Wextra)
endif()
add_test(NAME node_protocol_sections COMMAND test_node_protocol_sections)
