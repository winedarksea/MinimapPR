#pragma once

// Build-time wire sample mode, shared by every node_config.h so the knob, its
// default and its validation exist once. Include it from a node_config.h only:
// the runtime libraries take the resulting WireAudioSampleFormat through config
// structs (NodeRunner, audio-source configs), never through these macros.
//
//   -DMMPR_NODECFG_WIRE_SAMPLE_MODE=0  legacy pcm16 truncation (default; the
//                                      owner keeps it until modes 1/2 are benched)
//   -DMMPR_NODECFG_WIRE_SAMPLE_MODE=1  pcm16 + left gain shift + TPDF dither:
//                                      same bytes/RAM as mode 0, recovers the
//                                      quiet-site floor, gives up gain_shift x 6 dB
//                                      of acoustic overload headroom
//   -DMMPR_NODECFG_WIRE_SAMPLE_MODE=2  packed pcm24le: keeps both floor and AOP,
//                                      1.5x bytes (4 ch x 32 kHz = 3.07 Mbit/s raw)
//   -DMMPR_NODECFG_WIRE_GAIN_SHIFT_BITS=N  override the mode's default shift (0-8)
//
// Modes 1/2 need a server with the MMB3 0x0040 decoder: an older one skips the
// section as unknown and mis-scales mode 1 / mis-sizes mode 2. Upgrade the
// server before flashing them (firmware/README.md).

#include "mmpr/PcmSample.h"

#ifndef MMPR_NODECFG_WIRE_SAMPLE_MODE
#define MMPR_NODECFG_WIRE_SAMPLE_MODE 0
#endif

// Mode 1 default: 4 bits = +24 dB, lifting a ~-91 dBFS MEMS self-noise floor
// (~1 pcm16 LSB) to ~16 LSB while still clipping only ~24 dB below the mic's
// AOP. Unbenched estimate -- the owner's quiet-room/known-SPL bench sets it.
#ifndef MMPR_NODECFG_WIRE_GAIN_SHIFT_BITS
#define MMPR_NODECFG_WIRE_GAIN_SHIFT_BITS (MMPR_NODECFG_WIRE_SAMPLE_MODE == 1 ? 4 : 0)
#endif

static_assert(
    MMPR_NODECFG_WIRE_SAMPLE_MODE == 0 || MMPR_NODECFG_WIRE_SAMPLE_MODE == 1 ||
        MMPR_NODECFG_WIRE_SAMPLE_MODE == 2,
    "MMPR_NODECFG_WIRE_SAMPLE_MODE must be 0 (legacy pcm16), 1 (pcm16 shift+dither) or 2 (pcm24le)");
static_assert(
    MMPR_NODECFG_WIRE_SAMPLE_MODE != 0 || MMPR_NODECFG_WIRE_GAIN_SHIFT_BITS == 0,
    "wire mode 0 is the legacy format and takes no gain shift; use mode 1 or 2");

namespace mmpr {

inline constexpr WireAudioSampleFormat kNodeConfigWireAudioSampleFormat = makeWireAudioSampleFormat(
    static_cast<WireSampleMode>(MMPR_NODECFG_WIRE_SAMPLE_MODE),
    static_cast<uint8_t>(MMPR_NODECFG_WIRE_GAIN_SHIFT_BITS));

static_assert(
    isValidWireAudioSampleFormat(kNodeConfigWireAudioSampleFormat),
    "MMPR_NODECFG_WIRE_GAIN_SHIFT_BITS must be 0-8");

}  // namespace mmpr
