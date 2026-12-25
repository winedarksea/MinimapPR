#pragma once
#include "freertos/FreeRTOS.h"
inline SemaphoreHandle_t xSemaphoreCreateBinary() { return new FakeBinarySemaphore(); }
inline BaseType_t xSemaphoreGive(SemaphoreHandle_t semaphore) {
  std::lock_guard<std::mutex> lock(semaphore->mutex);
  semaphore->available = true;
  semaphore->changed.notify_one();
  return pdPASS;
}
inline BaseType_t xSemaphoreTake(SemaphoreHandle_t semaphore, uint32_t) {
  std::unique_lock<std::mutex> lock(semaphore->mutex);
  semaphore->changed.wait(lock, [semaphore] { return semaphore->available; });
  semaphore->available = false;
  return pdPASS;
}
