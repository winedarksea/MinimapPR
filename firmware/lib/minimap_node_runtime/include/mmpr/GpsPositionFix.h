#pragma once

#include <cstdint>

namespace mmpr {

// Full-precision GPS fix as held by NmeaGpsSource, for the MMB3 `0x0080
// position_fix` frame section. Pure struct (no pico headers) so host-tested
// serializers can consume it.
//
// Why double: an f32 latitude/longitude has ~24 bits of mantissa, i.e. ~1 m
// steps at 100-180 degrees, which is as large as an intra-array baseline. The
// legacy f32 `GeoPoint` in NodeDescriptor is still filled from this struct.
//
// Every optional field has its own `has*` flag; a value whose flag is false is
// zero and must not be serialized as if it were measured.
struct GpsPositionFix {
  // True while the receiver reports an active fix that has not gone stale.
  // When false, latitude/longitude/altitude are zero (NOT the fallback point;
  // the server decides placement for unplaced nodes).
  bool hasFix = false;
  double latitudeDeg = 0.0;   // WGS84, south negative
  double longitudeDeg = 0.0;  // WGS84, west negative

  bool hasAltitude = false;
  float altitudeMslM = 0.0f;  // GGA field 9: antenna altitude above mean sea level

  // GGA-sourced receiver quality. These are refreshed by every GGA sentence,
  // including no-fix ones (satellites in view can be non-zero before a fix).
  bool hasHorizontalDilution = false;
  float horizontalDilutionOfPrecision = 0.0f;
  bool hasSatellitesUsed = false;
  uint8_t satellitesUsed = 0;
  bool hasGgaFixQuality = false;
  uint8_t ggaFixQuality = 0;  // 0 invalid, 1 GPS, 2 DGPS, 4 RTK fixed, 5 RTK float, 6 dead reckoning

  // 0 = no fix, 2 = 2D, 3 = 3D (GSA when available, else altitude presence).
  uint8_t fixDimension = 0;
  // Node monotonic time (time_us_64) of the sentence that last refreshed the
  // fix; 0 when there is no fix.
  uint64_t fixMonotonicUs = 0;
};

}  // namespace mmpr
