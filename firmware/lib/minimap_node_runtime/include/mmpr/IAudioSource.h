#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "mmpr/PcmSample.h"
#include "mmpr/PcmSampleEncode.h"

namespace mmpr {

enum class AudioSourceType : uint8_t {
  kTdm = 0,
  kI2sMono = 1,
  kPdmDirect = 2,
  kSynthetic = 3,
  kSilence = 4,
};

struct AudioProducerSnapshot {
  bool valid = false;
  uint64_t capturedMonotonicUs = 0;
  double samplePosition = 0.0;
  uint64_t completedBlockCount = 0;
  uint32_t dmaRingSlotIndex = 0;
  uint32_t wordsTransferredInActiveBlock = 0;
  uint32_t wordsRemainingInActiveBlock = 0;
};

struct AudioCaptureTimestamp {
  uint64_t startSampleIndex = 0;
  uint64_t endSampleIndex = 0;
  uint64_t blockStartMonotonicUs = 0;
  uint64_t blockEndMonotonicUs = 0;
  uint64_t completedBlockCount = 0;
  uint32_t dmaRingSlotIndex = 0;
  uint32_t droppedBlocksBeforeCapture = 0;
};

class IAudioSource {
 public:
  virtual ~IAudioSource() = default;

  virtual bool begin() = 0;
  virtual uint32_t sampleRateHz() const = 0;
  virtual uint8_t channels() const = 0;
  virtual size_t frameSamples() const = 0;
  virtual AudioSourceType sourceType() const = 0;

  virtual bool readFrame(
      int16_t* interleavedOut,
      size_t samplesPerChannel,
      AudioCaptureTimestamp* captureTimestamp = nullptr) = 0;

  virtual uint32_t availableFrames() const { return 0; }
  virtual uint32_t ringFramesCapacity() const { return 0; }
  virtual uint32_t ringFramesHighWater() const { return 0; }

  virtual bool readFrameNonblocking(
      int16_t* interleavedOut,
      size_t samplesPerChannel,
      AudioCaptureTimestamp* captureTimestamp = nullptr) {
    if (availableFrames() == 0) {
      return false;
    }
    return readFrame(interleavedOut, samplesPerChannel, captureTimestamp);
  }

  // --- Wire sample format (PcmSample.h) ---------------------------------
  //
  // NodeRunner owns the build's wire format and refuses to start unless the
  // source can deliver it. The default covers pcm16-native sources (synthetic,
  // silence, PDM decimator): legacy pcm16, or pcm24 by exact widening. Sources
  // that capture wider words (TDM/I2S) override this to accept exactly the
  // format their config applies (gain shift, dither, 24-bit).
  virtual bool supportsWireSampleFormat(const WireAudioSampleFormat& format) const {
    return format.isLegacy() ||
           (format.bitsPerSample == 24 && format.gainShiftBits == 0 && format.flags == 0);
  }

  // 24-bit wire read (format.bitsPerSample == 24): each sample is the final
  // signed 24-bit wire value in an int32. The default reads pcm16 into the
  // front half of the buffer and widens in place from the end (an int32 slot
  // never overlaps an int16 slot that is still unread).
  virtual bool readFrame24(
      int32_t* interleavedOut,
      size_t samplesPerChannel,
      AudioCaptureTimestamp* captureTimestamp = nullptr) {
    if (interleavedOut == nullptr ||
        !readFrame(reinterpret_cast<int16_t*>(interleavedOut), samplesPerChannel, captureTimestamp)) {
      return false;
    }
    widenPcm16FrameInPlace(interleavedOut, samplesPerChannel * static_cast<size_t>(channels()));
    return true;
  }

  virtual bool readFrame24Nonblocking(
      int32_t* interleavedOut,
      size_t samplesPerChannel,
      AudioCaptureTimestamp* captureTimestamp = nullptr) {
    if (availableFrames() == 0) {
      return false;
    }
    return readFrame24(interleavedOut, samplesPerChannel, captureTimestamp);
  }

  virtual bool snapshotProducerState(
      AudioProducerSnapshot& producerSnapshot,
      bool callerAlreadyInIrqContext = false) const {
    (void)callerAlreadyInIrqContext;
    (void)producerSnapshot;
    return false;
  }

 protected:
  static void widenPcm16FrameInPlace(int32_t* buffer, size_t sampleCount) {
    const unsigned char* pcm16Bytes = reinterpret_cast<const unsigned char*>(buffer);
    for (size_t i = sampleCount; i-- > 0;) {
      int16_t pcm16 = 0;
      std::memcpy(&pcm16, pcm16Bytes + (i * sizeof(int16_t)), sizeof(int16_t));
      buffer[i] = widenPcm16ToSigned24(pcm16);
    }
  }
};

}  // namespace mmpr
