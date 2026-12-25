#pragma once

// The few FreeRTOS calls EspHttpFramePublisher makes, on std::thread.
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>

using BaseType_t = int;
#define pdPASS 1
#define portMAX_DELAY 0xffffffffu

struct FakeBinarySemaphore {
  std::mutex mutex;
  std::condition_variable changed;
  bool available = false;
};
using SemaphoreHandle_t = FakeBinarySemaphore*;
using TaskHandle_t = void*;
