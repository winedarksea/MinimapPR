#include "mmpr/SirithPicoTdmSource.h"

#if !defined(ARDUINO_ARCH_RP2040) && !defined(PICO_RP2040) && !defined(PICO_RP2350)
#error "SirithPicoTdmSource requires RP2040 or RP2350"
#endif

#if defined(ARDUINO)
#include <Arduino.h>
#define MMPR_PICO_LOG(...) Serial.printf(__VA_ARGS__)
#define MMPR_PICO_LOG_LINE(msg) Serial.println(msg)
#else
#include <cstdio>
#define MMPR_PICO_LOG(...) std::printf(__VA_ARGS__)
#define MMPR_PICO_LOG_LINE(msg) std::puts(msg)
#endif

#include <hardware/clocks.h>
#include <hardware/dma.h>
#include <hardware/gpio.h>
#include <hardware/irq.h>
#include <hardware/pio.h>
#include <hardware/pio_instructions.h>
#include <hardware/structs/dma.h>
#include <hardware/sync.h>
#include <pico/time.h>

#include <algorithm>
#include <new>

#include "mmpr_audio_rx.pio.h"

#include "mmpr/PcmSlotDecode.h"

namespace mmpr {
namespace {

constexpr uint32_t kPicoMaxGpio = 47;
constexpr uint32_t kDiagnosticLogEveryFrames = 200;

bool pinIsValid(uint8_t pin) {
  return pin <= kPicoMaxGpio;
}

const char* sampleEdgeName(PicoSerialSampleEdge sampleEdge) {
  return sampleEdge == PicoSerialSampleEdge::kFalling ? "falling" : "rising";
}

const char* dataPinBiasName(PicoSerialDataPinBias dataPinBias) {
  return dataPinBias == PicoSerialDataPinBias::kPullDown ? "pull_down" : "disabled";
}

void applyDataPinBias(uint8_t pin, PicoSerialDataPinBias dataPinBias) {
  gpio_disable_pulls(pin);
  if (dataPinBias == PicoSerialDataPinBias::kPullDown) {
    gpio_pull_down(pin);
  }
}

// applyCaptureBitOffset / decodeLeftJustifiedSlotToPcm16 now live in
// mmpr/PcmSlotDecode.h so the ESP32-S3 I2S capture path decodes identically.

void logTdmWordDiagnostics(const uint32_t* frameWords, const SirithPicoTdmConfig& config) {
  static uint32_t sDiagFrameCount = 0;
  if (!config.enableWordDiagnostics || (++sDiagFrameCount % kDiagnosticLogEveryFrames) != 0u) {
    return;
  }

  MMPR_PICO_LOG(
      "[tdm-diag] raw[0..3]=%08lX %08lX %08lX %08lX edge=%s offset=%d\n",
      static_cast<unsigned long>(frameWords[0]),
      static_cast<unsigned long>(frameWords[1]),
      static_cast<unsigned long>(frameWords[2]),
      static_cast<unsigned long>(frameWords[3]),
      sampleEdgeName(config.sampleEdge),
      static_cast<int>(config.captureBitOffset));

  for (uint8_t slot = 0; slot < config.tdmSlots; ++slot) {
    const uint32_t rawWord = frameWords[slot];
    const int16_t pcmMinusOne = decodeLeftJustifiedSlotToPcm16(rawWord, config.slotBits, config.validBits, -1);
    const int16_t pcmNominal =
        decodeLeftJustifiedSlotToPcm16(rawWord, config.slotBits, config.validBits, config.captureBitOffset);
    const int16_t pcmPlusOne = decodeLeftJustifiedSlotToPcm16(rawWord, config.slotBits, config.validBits, 1);
    MMPR_PICO_LOG(
        "[tdm-diag] slot=%u pcm[-1]=%d pcm[cur]=%d pcm[+1]=%d\n",
        static_cast<unsigned>(slot),
        static_cast<int>(pcmMinusOne),
        static_cast<int>(pcmNominal),
        static_cast<int>(pcmPlusOne));
  }
}

SirithPicoTdmSource* gActiveDmaSource = nullptr;

}  // namespace

SirithPicoTdmSource::SirithPicoTdmSource(const SirithPicoTdmPins& pins, const SirithPicoTdmConfig& config)
    : pins_(pins), config_(config), ditherState_{config.ditherSeed} {}

SirithPicoTdmSource::~SirithPicoTdmSource() {
  deinitDmaCapture();
  deinitPioStateMachine();
}

bool SirithPicoTdmSource::validateConfig() const {
  if (config_.sampleRateHz == 0 || config_.frameSamples == 0) {
    return false;
  }
  if (config_.ringFrames == 0 || config_.ringFrames > kMaxBufferedFrames) {
    return false;
  }

  if (config_.tdmSlots != 4 || config_.slotBits != 32 || config_.validBits == 0 ||
      config_.validBits > config_.slotBits) {
    return false;
  }

  if (!isValidWireAudioSampleFormat(config_.wireSampleFormat)) {
    return false;
  }

  const int captureBitOffset = static_cast<int>(config_.captureBitOffset);
  if (captureBitOffset <= -static_cast<int>(config_.slotBits) ||
      captureBitOffset >= static_cast<int>(config_.slotBits)) {
    return false;
  }

  if (!pinIsValid(pins_.dataIn) || !pinIsValid(pins_.bclk) || !pinIsValid(pins_.ws)) {
    return false;
  }

  if (pins_.dataIn == pins_.bclk || pins_.dataIn == pins_.ws || pins_.bclk == pins_.ws) {
    return false;
  }

  if (pins_.ws != (pins_.bclk + 1)) {
    return false;
  }

  for (uint8_t i = 0; i < 4; ++i) {
    if (config_.outputChannelToSlot[i] >= config_.tdmSlots) {
      return false;
    }
  }

  return true;
}

bool SirithPicoTdmSource::initPioStateMachine() {
  PIO selectedPio = pio0;
  int selectedSm = pio_claim_unused_sm(selectedPio, false);
  if (selectedSm < 0) {
    selectedPio = pio1;
    selectedSm = pio_claim_unused_sm(selectedPio, false);
    if (selectedSm < 0) {
      MMPR_PICO_LOG_LINE("[sirith-pico] no free PIO state machine");
      return false;
    }
  }

  const pio_program* selectedProgram =
      config_.sampleEdge == PicoSerialSampleEdge::kFalling
          ? &mmpr_sirith_tdm_in_falling_program
          : &mmpr_sirith_tdm_in_program;

  if (!pio_can_add_program(selectedPio, selectedProgram)) {
    pio_sm_unclaim(selectedPio, selectedSm);
    MMPR_PICO_LOG_LINE("[sirith-pico] no room for PIO TDM program");
    return false;
  }

  const uint32_t bitsPerFrame =
      static_cast<uint32_t>(config_.slotBits) * static_cast<uint32_t>(config_.tdmSlots);
  const uint32_t bitRateHz = config_.sampleRateHz * bitsPerFrame;
  // One setup instruction plus two instructions per captured TDM bit.
  const uint32_t smCyclesPerFrame = (bitsPerFrame * 2u) + 1u;
  const float smClockHz = static_cast<float>(config_.sampleRateHz) * static_cast<float>(smCyclesPerFrame);
  const float clkSysHz = static_cast<float>(clock_get_hz(clk_sys));
  const float clkDiv = clkSysHz / smClockHz;

  if (!(clkDiv >= 1.0f && clkDiv <= 65535.0f)) {
    pio_sm_unclaim(selectedPio, selectedSm);
    MMPR_PICO_LOG_LINE("[sirith-pico] unsupported sample rate for PIO clock divider");
    return false;
  }

  const uint programOffset = pio_add_program(selectedPio, selectedProgram);

  pio_gpio_init(selectedPio, pins_.dataIn);
  pio_gpio_init(selectedPio, pins_.bclk);
  pio_gpio_init(selectedPio, pins_.ws);

  gpio_set_dir(pins_.dataIn, GPIO_IN);
  // ADAU7112 only drives SDATA during the active portion of each TDM slot, so
  // the node config controls whether the idle bus is weakly biased or left
  // floating.
  applyDataPinBias(pins_.dataIn, config_.dataPinBias);

  gpio_set_dir(pins_.bclk, GPIO_OUT);
  gpio_set_dir(pins_.ws, GPIO_OUT);
  gpio_put(pins_.bclk, 0);
  gpio_put(pins_.ws, 0);

  if (config_.useSafeDriveStrength) {
#if defined(GPIO_DRIVE_STRENGTH_2MA)
    gpio_set_drive_strength(pins_.bclk, GPIO_DRIVE_STRENGTH_2MA);
    gpio_set_drive_strength(pins_.ws, GPIO_DRIVE_STRENGTH_2MA);
#endif
#if defined(GPIO_SLEW_RATE_SLOW)
    gpio_set_slew_rate(pins_.bclk, GPIO_SLEW_RATE_SLOW);
    gpio_set_slew_rate(pins_.ws, GPIO_SLEW_RATE_SLOW);
#endif
  }

  pio_sm_config smCfg = config_.sampleEdge == PicoSerialSampleEdge::kFalling
      ? mmpr_sirith_tdm_in_falling_program_get_default_config(programOffset)
      : mmpr_sirith_tdm_in_program_get_default_config(programOffset);
  sm_config_set_sideset_pins(&smCfg, pins_.bclk);
  sm_config_set_in_pins(&smCfg, pins_.dataIn);
  sm_config_set_in_shift(&smCfg, false, true, config_.slotBits);
  // Leave TX enabled so the host can push the frame-bit count into Y before
  // capture starts. DMA still services RX only.
  sm_config_set_fifo_join(&smCfg, PIO_FIFO_JOIN_NONE);
  sm_config_set_clkdiv(&smCfg, clkDiv);

  pio_sm_set_consecutive_pindirs(selectedPio, selectedSm, pins_.dataIn, 1, false);
  pio_sm_set_consecutive_pindirs(selectedPio, selectedSm, pins_.bclk, 2, true);

  pio_sm_init(selectedPio, selectedSm, programOffset, &smCfg);
  pio_sm_clear_fifos(selectedPio, selectedSm);
  pio_sm_restart(selectedPio, selectedSm);

  pio_sm_put_blocking(selectedPio, selectedSm, bitsPerFrame - 1u);
  pio_sm_exec(selectedPio, selectedSm, pio_encode_pull(false, false));
  pio_sm_exec(selectedPio, selectedSm, pio_encode_mov(pio_y, pio_osr));
  // Y is loaded, so TX is done: give RX all 8 entries (2 TDM frames). This SM
  // drives BCLK/FSYNC itself, so a full RX FIFO stalls the ADAU7112's clock and
  // corrupts samples. Unjoined, 4 entries give the DMA re-arm only 31 us at
  // 32 kHz when it collides with the PPS IRQ; joining doubles that margin.
  hw_set_bits(&selectedPio->sm[selectedSm].shiftctrl, PIO_SM0_SHIFTCTRL_FJOIN_RX_BITS);

  pio_ = selectedPio;
  sm_ = selectedSm;
  offset_ = programOffset;
  programInstalled_ = true;

  MMPR_PICO_LOG(
      "[sirith-pico] TDM started pio=%d sm=%d offset=%u sr=%lu bclk=%luHz ws=%luHz valid_bits=%u edge=%s bit_offset=%d bias=%s diag=%u\n",
      (selectedPio == pio0) ? 0 : 1,
      selectedSm,
      programOffset,
      static_cast<unsigned long>(config_.sampleRateHz),
      static_cast<unsigned long>(bitRateHz),
      static_cast<unsigned long>(config_.sampleRateHz),
      static_cast<unsigned>(config_.validBits),
      sampleEdgeName(config_.sampleEdge),
      static_cast<int>(config_.captureBitOffset),
      dataPinBiasName(config_.dataPinBias),
      static_cast<unsigned>(config_.enableWordDiagnostics ? 1u : 0u));

  return true;
}

bool SirithPicoTdmSource::initDmaCapture() {
  if (pio_ == nullptr || sm_ < 0 || wordsPerFrame_ == 0) {
    return false;
  }

  ringFramesCapacity_ = config_.ringFrames;
  dmaFrameWords_ = new (std::nothrow) uint32_t[wordsPerFrame_ * ringFramesCapacity_];
  if (dmaFrameWords_ == nullptr) {
    MMPR_PICO_LOG_LINE("[sirith-pico] unable to allocate DMA frame ring");
    return false;
  }

  dmaChannel_ = dma_claim_unused_channel(false);
  if (dmaChannel_ < 0) {
    MMPR_PICO_LOG_LINE("[sirith-pico] no free DMA channel");
    delete[] dmaFrameWords_;
    dmaFrameWords_ = nullptr;
    return false;
  }

  dma_channel_config dmaCfg = dma_channel_get_default_config(static_cast<uint>(dmaChannel_));
  channel_config_set_transfer_data_size(&dmaCfg, DMA_SIZE_32);
  channel_config_set_read_increment(&dmaCfg, false);
  channel_config_set_write_increment(&dmaCfg, true);
  channel_config_set_dreq(&dmaCfg, PIO_DREQ_NUM(reinterpret_cast<PIO>(pio_), sm_, false));

  dmaWriteFrameIndex_ = 0;
  dmaReadFrameIndex_ = 0;
  completedFrameCount_ = 0;
  ringFramesHighWater_ = 0;
  droppedFrameCount_ = 0;
  reportedDroppedFrameCount_ = 0;

  dma_channel_configure(
      static_cast<uint>(dmaChannel_),
      &dmaCfg,
      dmaFrameWords_,
      &reinterpret_cast<PIO>(pio_)->rxf[sm_],
      static_cast<uint32_t>(wordsPerFrame_),
      false);

  gActiveDmaSource = this;
  irq_set_exclusive_handler(DMA_IRQ_0, sDmaIrq);
  // The re-arm must beat the RX FIFO filling (see initPioStateMachine), so it
  // preempts the PPS capture and network IRQs rather than queueing behind them.
  irq_set_priority(DMA_IRQ_0, PICO_HIGHEST_IRQ_PRIORITY);
  dma_channel_acknowledge_irq0(static_cast<uint>(dmaChannel_));
  dma_channel_set_irq0_enabled(static_cast<uint>(dmaChannel_), true);
  irq_set_enabled(DMA_IRQ_0, true);
  dma_channel_start(static_cast<uint>(dmaChannel_));
  pio_sm_set_enabled(reinterpret_cast<PIO>(pio_), sm_, true);
  return true;
}

void SirithPicoTdmSource::deinitPioStateMachine() {
  if (!initialized_ && pio_ == nullptr) {
    return;
  }

  PIO pio = reinterpret_cast<PIO>(pio_);
  if (pio != nullptr && sm_ >= 0) {
    pio_sm_set_enabled(pio, sm_, false);
    pio_sm_unclaim(pio, sm_);
  }

  if (pio != nullptr && programInstalled_) {
    if (config_.sampleEdge == PicoSerialSampleEdge::kFalling) {
      pio_remove_program(pio, &mmpr_sirith_tdm_in_falling_program, offset_);
    } else {
      pio_remove_program(pio, &mmpr_sirith_tdm_in_program, offset_);
    }
  }

  gpio_put(pins_.bclk, 0);
  gpio_put(pins_.ws, 0);
  gpio_set_dir(pins_.bclk, GPIO_IN);
  gpio_set_dir(pins_.ws, GPIO_IN);

  pio_ = nullptr;
  sm_ = -1;
  offset_ = 0;
  programInstalled_ = false;
  initialized_ = false;
}

void SirithPicoTdmSource::deinitDmaCapture() {
  if (dmaChannel_ >= 0) {
    irq_set_enabled(DMA_IRQ_0, false);
    dma_channel_set_irq0_enabled(static_cast<uint>(dmaChannel_), false);
    dma_channel_acknowledge_irq0(static_cast<uint>(dmaChannel_));
    dma_channel_abort(static_cast<uint>(dmaChannel_));
    dma_channel_unclaim(static_cast<uint>(dmaChannel_));
    dmaChannel_ = -1;
  }

  if (gActiveDmaSource == this) {
    gActiveDmaSource = nullptr;
  }

  delete[] dmaFrameWords_;
  dmaFrameWords_ = nullptr;
  dmaWriteFrameIndex_ = 0;
  dmaReadFrameIndex_ = 0;
  completedFrameCount_ = 0;
  ringFramesHighWater_ = 0;
  droppedFrameCount_ = 0;
  reportedDroppedFrameCount_ = 0;
  nextProducedStartSampleIndex_ = 0;
  nextCompletedBlockCount_ = 0;
}

bool SirithPicoTdmSource::begin() {
  deinitDmaCapture();
  deinitPioStateMachine();

  if (!validateConfig()) {
    MMPR_PICO_LOG_LINE("[sirith-pico] invalid TDM config");
    return false;
  }

  if (!initPioStateMachine()) {
    return false;
  }

  wordsPerFrame_ = config_.frameSamples * config_.tdmSlots;
  frameDurationUs_ =
      static_cast<uint64_t>((static_cast<double>(config_.frameSamples) * 1000000.0) /
                            static_cast<double>(config_.sampleRateHz));
  if (!initDmaCapture()) {
    deinitPioStateMachine();
    return false;
  }
  initialized_ = true;
  return true;
}

bool SirithPicoTdmSource::supportsWireSampleFormat(const WireAudioSampleFormat& format) const {
  // Exactly the format this source was configured to encode, so a node main that
  // configures source and runner differently fails at begin() instead of
  // mislabelling the payload.
  return isValidWireAudioSampleFormat(format) && format == config_.wireSampleFormat;
}

const uint32_t* SirithPicoTdmSource::acquireCompletedFrame(AudioCaptureTimestamp* captureTimestamp) {
  uint32_t readFrameIndex = 0;
  uint64_t blockEndUs = 0;
  uint64_t blockStartSampleIndex = 0;
  uint64_t completedBlockCount = 0;
  uint32_t droppedFramesBeforeCapture = 0;
  while (true) {
    const uint32_t irqState = save_and_disable_interrupts();
    if (completedFrameCount_ == 0) {
      restore_interrupts(irqState);
      tight_loop_contents();
      continue;
    }
    readFrameIndex = dmaReadFrameIndex_;
    blockStartSampleIndex = blockStartSampleIndex_[readFrameIndex];
    blockEndUs = blockEndMonotonicUs_[readFrameIndex];
    completedBlockCount = completedBlockCountBySlot_[readFrameIndex];
    droppedFramesBeforeCapture = droppedFrameCount_ - reportedDroppedFrameCount_;
    reportedDroppedFrameCount_ = droppedFrameCount_;
    // Reserve this slot before re-enabling interrupts. If the DMA producer
    // overruns while we are deinterleaving the captured words, its IRQ path
    // may advance dmaReadFrameIndex_ to drop old frames. The previous design
    // advanced the read index only AFTER the copy, which let the consumer
    // write an older index back and re-read stale slots, producing backward
    // sample-index jumps and repeated packet ranges at the node layer.
    dmaReadFrameIndex_ = (readFrameIndex + 1u) % ringFramesCapacity_;
    --completedFrameCount_;
    restore_interrupts(irqState);
    break;
  }

  if (captureTimestamp != nullptr) {
    captureTimestamp->startSampleIndex = blockStartSampleIndex;
    captureTimestamp->endSampleIndex = blockStartSampleIndex + config_.frameSamples;
    captureTimestamp->blockEndMonotonicUs = blockEndUs;
    captureTimestamp->blockStartMonotonicUs =
        (blockEndUs >= frameDurationUs_) ? (blockEndUs - frameDurationUs_) : 0;
    captureTimestamp->completedBlockCount = completedBlockCount;
    captureTimestamp->dmaRingSlotIndex = readFrameIndex;
    captureTimestamp->droppedBlocksBeforeCapture = droppedFramesBeforeCapture;
  }

  const uint32_t* frameWords = dmaFrameWords_ + (readFrameIndex * wordsPerFrame_);
  logTdmWordDiagnostics(frameWords, config_);
  return frameWords;
}

bool SirithPicoTdmSource::readFrame(
    int16_t* interleavedOut,
    size_t samplesPerChannel,
    AudioCaptureTimestamp* captureTimestamp) {
  if (!initialized_ || interleavedOut == nullptr || samplesPerChannel != config_.frameSamples ||
      dmaFrameWords_ == nullptr) {
    return false;
  }
  const uint32_t* frameWords = acquireCompletedFrame(captureTimestamp);
  for (size_t i = 0; i < config_.frameSamples; ++i) {
    const uint32_t* slotWords = frameWords + (i * 4u);
    for (uint8_t channel = 0; channel < 4; ++channel) {
      interleavedOut[(i * 4u) + channel] = decodeLeftJustifiedSlotToWirePcm16(
          slotWords[config_.outputChannelToSlot[channel]],
          config_.slotBits,
          config_.validBits,
          config_.captureBitOffset,
          config_.wireSampleFormat,
          ditherState_);
    }
  }
  return true;
}

bool SirithPicoTdmSource::readFrame24(
    int32_t* interleavedOut,
    size_t samplesPerChannel,
    AudioCaptureTimestamp* captureTimestamp) {
  if (!initialized_ || interleavedOut == nullptr || samplesPerChannel != config_.frameSamples ||
      dmaFrameWords_ == nullptr) {
    return false;
  }
  const uint32_t* frameWords = acquireCompletedFrame(captureTimestamp);
  for (size_t i = 0; i < config_.frameSamples; ++i) {
    const uint32_t* slotWords = frameWords + (i * 4u);
    for (uint8_t channel = 0; channel < 4; ++channel) {
      interleavedOut[(i * 4u) + channel] = decodeLeftJustifiedSlotToWireSigned24(
          slotWords[config_.outputChannelToSlot[channel]],
          config_.slotBits,
          config_.validBits,
          config_.captureBitOffset,
          config_.wireSampleFormat);
    }
  }
  return true;
}

uint32_t SirithPicoTdmSource::availableFrames() const {
  if (!initialized_) {
    return 0;
  }
  const uint32_t irqState = save_and_disable_interrupts();
  const uint32_t completedFrames = completedFrameCount_;
  restore_interrupts(irqState);
  return completedFrames;
}

bool SirithPicoTdmSource::readFrameNonblocking(
    int16_t* interleavedOut,
    size_t samplesPerChannel,
    AudioCaptureTimestamp* captureTimestamp) {
  if (availableFrames() == 0) {
    return false;
  }
  return readFrame(interleavedOut, samplesPerChannel, captureTimestamp);
}

bool SirithPicoTdmSource::snapshotProducerState(
    AudioProducerSnapshot& producerSnapshot,
    bool callerAlreadyInIrqContext) const {
  producerSnapshot = {};
  if (!initialized_ || dmaChannel_ < 0 || wordsPerFrame_ == 0) {
    return false;
  }

  // Masked even from the PPS IRQ: the higher-priority DMA IRQ could otherwise
  // advance the block between these reads and skew the snapshot by one block.
  (void)callerAlreadyInIrqContext;
  const uint32_t irqState = save_and_disable_interrupts();
  const uint64_t activeBlockStartSampleIndex = nextProducedStartSampleIndex_;
  const uint64_t completedBlockCount = nextCompletedBlockCount_;
  const uint32_t dmaRingSlotIndex = dmaWriteFrameIndex_;
  dma_channel_hw_t* channelHw = dma_channel_hw_addr(static_cast<uint>(dmaChannel_));
  const uint32_t wordsRemaining = channelHw->transfer_count;
  restore_interrupts(irqState);

  const uint32_t clampedWordsRemaining = std::min<uint32_t>(wordsRemaining, static_cast<uint32_t>(wordsPerFrame_));
  const uint32_t wordsTransferred = static_cast<uint32_t>(wordsPerFrame_) - clampedWordsRemaining;
  const double sampleOffset = static_cast<double>(wordsTransferred) / static_cast<double>(config_.tdmSlots);

  producerSnapshot.valid = true;
  producerSnapshot.capturedMonotonicUs = time_us_64();
  producerSnapshot.samplePosition = static_cast<double>(activeBlockStartSampleIndex) + sampleOffset;
  producerSnapshot.completedBlockCount = completedBlockCount;
  producerSnapshot.dmaRingSlotIndex = dmaRingSlotIndex;
  producerSnapshot.wordsTransferredInActiveBlock = wordsTransferred;
  producerSnapshot.wordsRemainingInActiveBlock = clampedWordsRemaining;
  return true;
}

// RAM-resident: an XIP cache miss would eat into the FIFO margin.
void __not_in_flash_func(SirithPicoTdmSource::onDmaIrq)() {
  if (dmaChannel_ < 0 || !dma_channel_get_irq0_status(static_cast<uint>(dmaChannel_))) {
    return;
  }

  dma_channel_acknowledge_irq0(static_cast<uint>(dmaChannel_));
  blockStartSampleIndex_[dmaWriteFrameIndex_] = nextProducedStartSampleIndex_;
  nextProducedStartSampleIndex_ += config_.frameSamples;
  blockEndMonotonicUs_[dmaWriteFrameIndex_] = time_us_64();
  completedBlockCountBySlot_[dmaWriteFrameIndex_] = ++nextCompletedBlockCount_;
  if (completedFrameCount_ == ringFramesCapacity_) {
    dmaReadFrameIndex_ = (dmaReadFrameIndex_ + 1u) % ringFramesCapacity_;
    ++droppedFrameCount_;
  } else {
    ++completedFrameCount_;
    if (completedFrameCount_ > ringFramesHighWater_) {
      ringFramesHighWater_ = completedFrameCount_;
    }
  }

  dmaWriteFrameIndex_ = (dmaWriteFrameIndex_ + 1u) % ringFramesCapacity_;
  dma_channel_set_write_addr(
      static_cast<uint>(dmaChannel_),
      dmaFrameWords_ + (dmaWriteFrameIndex_ * wordsPerFrame_),
      false);
  dma_channel_set_trans_count(static_cast<uint>(dmaChannel_), static_cast<uint32_t>(wordsPerFrame_), true);
}

void __not_in_flash_func(SirithPicoTdmSource::sDmaIrq)() {
  if (gActiveDmaSource != nullptr) {
    gActiveDmaSource->onDmaIrq();
  }
}

}  // namespace mmpr
