#pragma once

// Host stand-in for newlib's <malloc.h> (PlatformTime.h freeHeapBytes). The
// linker-script heap symbols it reads (__end__, __HeapLimit) are defined by the
// host test that includes NodeRunner.

#include <cstddef>

struct mallinfo {
  size_t uordblks = 0;
};

inline struct mallinfo mallinfo() { return {}; }
