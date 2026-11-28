#pragma once

// MMB3 frame section 0x0080 `position_fix`: the node's full-precision GPS fix
// plus the heading baked into the sensor offsets it reports. Emitted on the
// first frame of a batch only; the legacy f32 NodeDescriptor geo point is
// still sent alongside it.
//
// Section payload, 36 bytes, little-endian, fixed size (every field is always
// written; a field whose flag is clear is zero and must be ignored):
//   off  0  u16  flags (kPositionFixFlag* below)
//   off  2  f64  latitude_deg            WGS84, south negative      (has_fix)
//   off 10  f64  longitude_deg           WGS84, west negative       (has_fix)
//   off 18  f32  altitude_msl_m          GGA antenna altitude MSL   (has_altitude)
//   off 22  f32  hdop                    GGA horizontal dilution    (has_hdop)
//   off 26  f32  horizontal_accuracy_m   1-sigma, needs GST/UBX     (has_horizontal_accuracy)
//   off 30  u8   satellites_used         GGA field 7                (has_satellites_used)
//   off 31  u8   gga_fix_quality         0 invalid,1 GPS,2 DGPS,4 RTK fixed,5 RTK float,6 DR
//                                                                   (has_gga_fix_quality)
//   off 32  f32  baked_heading_deg       angle theta the firmware already rotated
//                                        its reported sensor offsets by:
//                                        x' = x cos(theta) - y sin(theta),
//                                        y' = x sin(theta) + y cos(theta)
//                                        (de-rotate by -theta)      (has_baked_heading)
//
// A node with no position source emits no section at all (legacy bytes). A node
// with a GPS but no fix emits the section with has_fix clear: "unplaced", which
// is distinct from "no GPS". Pure C++ so host tests can encode it.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "mmpr/GpsPositionFix.h"

namespace mmpr {

constexpr uint16_t kPositionFixFlagHasFix = 0x0001u;
constexpr uint16_t kPositionFixFlagHasAltitude = 0x0002u;
constexpr uint16_t kPositionFixFlagHasHdop = 0x0004u;
constexpr uint16_t kPositionFixFlagHasHorizontalAccuracy = 0x0008u;
constexpr uint16_t kPositionFixFlagHasSatellitesUsed = 0x0010u;
constexpr uint16_t kPositionFixFlagHasGgaFixQuality = 0x0020u;
constexpr uint16_t kPositionFixFlagHasBakedHeading = 0x0040u;

constexpr size_t kPositionFixSectionBytes = 36;

struct WirePositionFix {
  uint16_t flags = 0;
  double latitudeDeg = 0.0;
  double longitudeDeg = 0.0;
  float altitudeMslM = 0.0f;
  float horizontalDilutionOfPrecision = 0.0f;
  float horizontalAccuracyM = 0.0f;
  uint8_t satellitesUsed = 0;
  uint8_t ggaFixQuality = 0;
  float bakedHeadingDeg = 0.0f;
};

// gpsFix == nullptr: the node has no GPS receiver (only the heading can be set).
// Horizontal accuracy is never set from NMEA GGA/RMC; it needs GST or UBX.
inline WirePositionFix makeWirePositionFix(
    const GpsPositionFix* gpsFix,
    bool hasBakedHeading,
    float bakedHeadingDeg) {
  WirePositionFix wire;
  if (gpsFix != nullptr) {
    if (gpsFix->hasFix) {
      wire.flags |= kPositionFixFlagHasFix;
      wire.latitudeDeg = gpsFix->latitudeDeg;
      wire.longitudeDeg = gpsFix->longitudeDeg;
      if (gpsFix->hasAltitude) {
        wire.flags |= kPositionFixFlagHasAltitude;
        wire.altitudeMslM = gpsFix->altitudeMslM;
      }
    }
    if (gpsFix->hasHorizontalDilution) {
      wire.flags |= kPositionFixFlagHasHdop;
      wire.horizontalDilutionOfPrecision = gpsFix->horizontalDilutionOfPrecision;
    }
    if (gpsFix->hasSatellitesUsed) {
      wire.flags |= kPositionFixFlagHasSatellitesUsed;
      wire.satellitesUsed = gpsFix->satellitesUsed;
    }
    if (gpsFix->hasGgaFixQuality) {
      wire.flags |= kPositionFixFlagHasGgaFixQuality;
      wire.ggaFixQuality = gpsFix->ggaFixQuality;
    }
  }
  if (hasBakedHeading) {
    wire.flags |= kPositionFixFlagHasBakedHeading;
    wire.bakedHeadingDeg = bakedHeadingDeg;
  }
  return wire;
}

namespace position_fix_detail {
inline void writeLeU64(uint8_t* out, uint64_t value) {
  for (unsigned i = 0; i < 8; ++i) {
    out[i] = static_cast<uint8_t>((value >> (8u * i)) & 0xffu);
  }
}
inline void writeLeU32(uint8_t* out, uint32_t value) {
  for (unsigned i = 0; i < 4; ++i) {
    out[i] = static_cast<uint8_t>((value >> (8u * i)) & 0xffu);
  }
}
inline void writeLeF64(uint8_t* out, double value) {
  uint64_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value), "double must be 64 bits");
  std::memcpy(&bits, &value, sizeof(bits));
  writeLeU64(out, bits);
}
inline void writeLeF32(uint8_t* out, float value) {
  uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value), "float must be 32 bits");
  std::memcpy(&bits, &value, sizeof(bits));
  writeLeU32(out, bits);
}
}  // namespace position_fix_detail

// Section 0x0080 payload bytes, in wire order. Fields whose flag is clear are
// written as zero whatever the struct holds, so stale values never leak.
inline void encodePositionFixSection(
    const WirePositionFix& fix,
    uint8_t (&outSectionBytes)[kPositionFixSectionBytes]) {
  using namespace position_fix_detail;
  const uint16_t flags = fix.flags;
  const bool hasFix = (flags & kPositionFixFlagHasFix) != 0;
  outSectionBytes[0] = static_cast<uint8_t>(flags & 0xffu);
  outSectionBytes[1] = static_cast<uint8_t>(flags >> 8);
  writeLeF64(outSectionBytes + 2, hasFix ? fix.latitudeDeg : 0.0);
  writeLeF64(outSectionBytes + 10, hasFix ? fix.longitudeDeg : 0.0);
  writeLeF32(outSectionBytes + 18, (flags & kPositionFixFlagHasAltitude) != 0 ? fix.altitudeMslM : 0.0f);
  writeLeF32(
      outSectionBytes + 22,
      (flags & kPositionFixFlagHasHdop) != 0 ? fix.horizontalDilutionOfPrecision : 0.0f);
  writeLeF32(
      outSectionBytes + 26,
      (flags & kPositionFixFlagHasHorizontalAccuracy) != 0 ? fix.horizontalAccuracyM : 0.0f);
  outSectionBytes[30] = (flags & kPositionFixFlagHasSatellitesUsed) != 0 ? fix.satellitesUsed : 0;
  outSectionBytes[31] = (flags & kPositionFixFlagHasGgaFixQuality) != 0 ? fix.ggaFixQuality : 0;
  writeLeF32(
      outSectionBytes + 32,
      (flags & kPositionFixFlagHasBakedHeading) != 0 ? fix.bakedHeadingDeg : 0.0f);
}

}  // namespace mmpr
