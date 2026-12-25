#pragma once
#include "freertos/FreeRTOS.h"
inline BaseType_t xTaskCreatePinnedToCore(
    void (*entry)(void*), const char*, uint32_t, void* context, uint32_t, TaskHandle_t* handle, int) {
  *handle = context;
  std::thread(entry, context).detach();
  return pdPASS;
}
inline void vTaskDelete(TaskHandle_t) {}
