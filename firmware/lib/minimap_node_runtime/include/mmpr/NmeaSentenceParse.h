#pragma once

#include <cstddef>
#include <cstdint>

// Pure NMEA 0183 sentence parsing (no pico/hardware headers) so it can be
// host-tested. NmeaGpsSource owns the UART, state machine and clock discipline;
// this module only turns one checksummed line into a ParsedNmeaSentence.

namespace mmpr {

struct ParsedNmeaSentence {
  bool hasFix = false;
  bool hasLocation = false;
  bool hasAltitude = false;
  bool hasUtcDateTime = false;
  // Set by GGA/RMC/GLL: the sentence states fix/no-fix. A no-fix statement
  // drives NmeaGpsSource's reset path.
  bool hasFixDimension = false;
  // GSA is the authoritative 2D/3D classification. Kept separate from
  // hasFixDimension so a GSA sentence (which carries no location) never trips
  // the no-fix reset path used by GGA/RMC/GLL.
  bool hasGsaFixType = false;
  // GGA-only receiver quality fields; each present even on no-fix GGA when the
  // receiver fills it.
  bool isGgaSentence = false;
  bool hasGgaFixQuality = false;
  bool hasSatellitesUsed = false;
  bool hasHorizontalDilution = false;

  double latitudeDeg = 0.0;
  double longitudeDeg = 0.0;
  float altitudeMslM = 0.0f;
  float horizontalDilutionOfPrecision = 0.0f;
  uint8_t ggaFixQuality = 0;
  uint8_t satellitesUsed = 0;
  uint8_t fixDimension = 0;
  uint8_t gsaFixType = 0;  // 1 = no fix, 2 = 2D, 3 = 3D
  uint16_t year = 0;
  uint8_t month = 0;
  uint8_t day = 0;
  uint8_t hour = 0;
  uint8_t minute = 0;
  uint8_t second = 0;
  uint16_t millisecond = 0;
};

// Pre-tokenized view of an NMEA sentence body. tokenizeNmeaBody rewrites commas
// in the source buffer to '\0' once and exposes each field as a pointer into
// that buffer, so the buffer must outlive the view.
struct NmeaFieldTokens {
  static constexpr size_t kMaxFields = 24;
  const char* fields[kMaxFields] = {};
  size_t fieldCount = 0;
};

// Body buffer bound: NMEA 0183 caps a sentence at 82 chars including "$" and
// "*hh\r\n", so 96 leaves headroom for receivers that run slightly long.
constexpr size_t kNmeaSentenceBodyCapacity = 96;

// "$...*hh" with hh the XOR of every byte between '$' and '*'.
bool validateNmeaChecksum(const char* line);

// Parses one full line ("$GPGGA,...*hh"). Returns false on a bad checksum, an
// unsupported sentence type (GGA/RMC/GLL/GSA/ZDA are supported), or a
// malformed field that the sentence needs. A well-formed no-fix sentence
// returns true with hasFixDimension set and hasFix false.
bool parseNmeaSentence(const char* line, ParsedNmeaSentence& outSentence);

// Field-level helpers, exposed for tests and for diagnostics.
bool nmeaSentenceTypeMatches(const char* body, const char* sentenceType);
void tokenizeNmeaBody(char* body, NmeaFieldTokens& outTokens);
const char* nmeaFieldAt(const NmeaFieldTokens& tokens, size_t fieldIndex);
// ddmm.mmmm (degreeDigits = 2) or dddmm.mmmm (degreeDigits = 3) to decimal
// degrees in double precision.
bool parseNmeaCoordinateDeg(const char* field, int degreeDigits, double& coordinateDeg);
// Hemisphere must be N/S (latitude) or E/W (longitude); anything else fails
// rather than silently assuming north/east.
bool parseNmeaLatitude(const char* field, const char* hemisphere, double& latitudeDeg);
bool parseNmeaLongitude(const char* field, const char* hemisphere, double& longitudeDeg);
bool parseNmeaFloatField(const char* field, float& value);
bool parseNmeaIntField(const char* field, int& value);
bool parseNmeaUtcTimeField(
    const char* field,
    uint8_t& hour,
    uint8_t& minute,
    uint8_t& second,
    uint16_t& millisecond);
bool parseNmeaRmcDateField(const char* field, uint16_t& year, uint8_t& month, uint8_t& day);

uint64_t nmeaUtcToUnixEpochNs(
    uint16_t year,
    uint8_t month,
    uint8_t day,
    uint8_t hour,
    uint8_t minute,
    uint8_t second,
    uint16_t millisecond);

}  // namespace mmpr
