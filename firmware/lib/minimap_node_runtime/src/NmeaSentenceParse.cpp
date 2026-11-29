#include "mmpr/NmeaSentenceParse.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace mmpr {
namespace {

constexpr uint64_t kNsPerSecond = 1000000000ULL;
constexpr uint64_t kNsPerMillisecond = 1000000ULL;
constexpr double kMinutesPerDegree = 60.0;
constexpr double kMaxLatitudeDeg = 90.0;
constexpr double kMaxLongitudeDeg = 180.0;

// GGA field indices (field 0 is the talker+type header).
constexpr size_t kGgaLatitudeField = 2;
constexpr size_t kGgaLatitudeHemisphereField = 3;
constexpr size_t kGgaLongitudeField = 4;
constexpr size_t kGgaLongitudeHemisphereField = 5;
constexpr size_t kGgaFixQualityField = 6;
constexpr size_t kGgaSatellitesUsedField = 7;
constexpr size_t kGgaHorizontalDilutionField = 8;
constexpr size_t kGgaAltitudeMslField = 9;

int64_t daysFromCivil(int year, unsigned month, unsigned day) {
  year -= month <= 2;
  const int era = (year >= 0 ? year : year - 399) / 400;
  const unsigned yearOfEra = static_cast<unsigned>(year - era * 400);
  const unsigned dayOfYear = (153 * (month + (month > 2 ? -3 : 9)) + 2) / 5 + day - 1;
  const unsigned dayOfEra = yearOfEra * 365 + yearOfEra / 4 - yearOfEra / 100 + dayOfYear;
  return era * 146097 + static_cast<int>(dayOfEra) - 719468;
}

bool isFieldEmpty(const char* field) {
  return field == nullptr || field[0] == '\0';
}

bool isAsciiDigit(char character) {
  return character >= '0' && character <= '9';
}

bool parseGgaSentence(char* body, ParsedNmeaSentence& outSentence) {
  NmeaFieldTokens tokens;
  tokenizeNmeaBody(body, tokens);
  outSentence.isGgaSentence = true;

  // Quality fields are captured before the fix check: satellites/HDOP on a
  // no-fix GGA still tell the operator how close the receiver is to locking.
  int satellitesUsed = 0;
  if (parseNmeaIntField(nmeaFieldAt(tokens, kGgaSatellitesUsedField), satellitesUsed) &&
      satellitesUsed >= 0 && satellitesUsed <= UINT8_MAX) {
    outSentence.hasSatellitesUsed = true;
    outSentence.satellitesUsed = static_cast<uint8_t>(satellitesUsed);
  }
  float horizontalDilution = 0.0f;
  if (parseNmeaFloatField(nmeaFieldAt(tokens, kGgaHorizontalDilutionField), horizontalDilution) &&
      horizontalDilution >= 0.0f) {
    outSentence.hasHorizontalDilution = true;
    outSentence.horizontalDilutionOfPrecision = horizontalDilution;
  }

  int fixQuality = 0;
  const bool fixQualityParsed =
      parseNmeaIntField(nmeaFieldAt(tokens, kGgaFixQualityField), fixQuality) &&
      fixQuality >= 0 && fixQuality <= UINT8_MAX;
  if (fixQualityParsed) {
    outSentence.hasGgaFixQuality = true;
    outSentence.ggaFixQuality = static_cast<uint8_t>(fixQuality);
  }
  if (!fixQualityParsed || fixQuality == 0) {
    outSentence.hasFixDimension = true;
    outSentence.fixDimension = 0;
    return true;
  }

  if (!parseNmeaLatitude(
          nmeaFieldAt(tokens, kGgaLatitudeField),
          nmeaFieldAt(tokens, kGgaLatitudeHemisphereField),
          outSentence.latitudeDeg) ||
      !parseNmeaLongitude(
          nmeaFieldAt(tokens, kGgaLongitudeField),
          nmeaFieldAt(tokens, kGgaLongitudeHemisphereField),
          outSentence.longitudeDeg)) {
    return false;
  }

  outSentence.hasFix = true;
  outSentence.hasLocation = true;
  // GGA's fix-quality field (1 = GPS, 2 = DGPS, 4/5 = RTK, ...) does not encode
  // 2D vs 3D; that comes from GSA or, failing that, altitude availability.
  float altitudeMslM = 0.0f;
  if (parseNmeaFloatField(nmeaFieldAt(tokens, kGgaAltitudeMslField), altitudeMslM)) {
    outSentence.hasAltitude = true;
    outSentence.altitudeMslM = altitudeMslM;
  }
  return true;
}

bool parseRmcSentence(char* body, ParsedNmeaSentence& outSentence) {
  NmeaFieldTokens tokens;
  tokenizeNmeaBody(body, tokens);

  const char* timeField = nmeaFieldAt(tokens, 1);
  const char* statusField = nmeaFieldAt(tokens, 2);
  const char* dateField = nmeaFieldAt(tokens, 9);

  const bool active = (statusField != nullptr && statusField[0] == 'A');
  outSentence.hasFixDimension = true;
  outSentence.fixDimension = active ? 2 : 0;

  if (active &&
      parseNmeaLatitude(nmeaFieldAt(tokens, 3), nmeaFieldAt(tokens, 4), outSentence.latitudeDeg) &&
      parseNmeaLongitude(nmeaFieldAt(tokens, 5), nmeaFieldAt(tokens, 6), outSentence.longitudeDeg)) {
    outSentence.hasFix = true;
    outSentence.hasLocation = true;
    // RMC's mode field reports fix quality, not dimensionality, and RMC has no
    // altitude: leave 2D/3D to GSA/GGA so a 3D label always has altitude.
  }

  if (parseNmeaUtcTimeField(
          timeField,
          outSentence.hour,
          outSentence.minute,
          outSentence.second,
          outSentence.millisecond) &&
      parseNmeaRmcDateField(dateField, outSentence.year, outSentence.month, outSentence.day)) {
    outSentence.hasUtcDateTime = true;
  }
  return true;
}

bool parseGllSentence(char* body, ParsedNmeaSentence& outSentence) {
  NmeaFieldTokens tokens;
  tokenizeNmeaBody(body, tokens);

  const char* statusField = nmeaFieldAt(tokens, 6);
  const bool active = (statusField != nullptr && statusField[0] == 'A');
  outSentence.hasFixDimension = true;
  outSentence.fixDimension = active ? 2 : 0;
  if (!active) {
    return true;
  }

  if (!parseNmeaLatitude(nmeaFieldAt(tokens, 1), nmeaFieldAt(tokens, 2), outSentence.latitudeDeg) ||
      !parseNmeaLongitude(nmeaFieldAt(tokens, 3), nmeaFieldAt(tokens, 4), outSentence.longitudeDeg)) {
    return false;
  }
  outSentence.hasFix = true;
  outSentence.hasLocation = true;
  return true;
}

bool parseGsaSentence(char* body, ParsedNmeaSentence& outSentence) {
  NmeaFieldTokens tokens;
  tokenizeNmeaBody(body, tokens);

  // Field 2 is the fix type: 1 = no fix, 2 = 2D, 3 = 3D.
  int fixType = 0;
  if (!parseNmeaIntField(nmeaFieldAt(tokens, 2), fixType) || fixType < 1 || fixType > 3) {
    return false;
  }
  outSentence.hasGsaFixType = true;
  outSentence.gsaFixType = static_cast<uint8_t>(fixType);
  return true;
}

bool parseZdaSentence(char* body, ParsedNmeaSentence& outSentence) {
  NmeaFieldTokens tokens;
  tokenizeNmeaBody(body, tokens);

  int day = 0;
  int month = 0;
  int year = 0;
  if (!parseNmeaUtcTimeField(
          nmeaFieldAt(tokens, 1),
          outSentence.hour,
          outSentence.minute,
          outSentence.second,
          outSentence.millisecond) ||
      !parseNmeaIntField(nmeaFieldAt(tokens, 2), day) ||
      !parseNmeaIntField(nmeaFieldAt(tokens, 3), month) ||
      !parseNmeaIntField(nmeaFieldAt(tokens, 4), year)) {
    return false;
  }
  outSentence.hasUtcDateTime = true;
  outSentence.day = static_cast<uint8_t>(day);
  outSentence.month = static_cast<uint8_t>(month);
  outSentence.year = static_cast<uint16_t>(year);
  return true;
}

}  // namespace

bool validateNmeaChecksum(const char* line) {
  if (line == nullptr || line[0] != '$') {
    return false;
  }
  const char* checksumDelimiter = std::strchr(line, '*');
  if (checksumDelimiter == nullptr || checksumDelimiter[1] == '\0' || checksumDelimiter[2] == '\0') {
    return false;
  }

  uint8_t checksum = 0;
  for (const char* cursor = line + 1; cursor < checksumDelimiter; ++cursor) {
    checksum ^= static_cast<uint8_t>(*cursor);
  }

  char expected[3] = {checksumDelimiter[1], checksumDelimiter[2], '\0'};
  char* end = nullptr;
  const long parsed = std::strtol(expected, &end, 16);
  return end != nullptr && *end == '\0' && parsed == checksum;
}

bool parseNmeaSentence(const char* line, ParsedNmeaSentence& outSentence) {
  if (!validateNmeaChecksum(line)) {
    return false;
  }

  char body[kNmeaSentenceBodyCapacity] = {};
  size_t bodyLength = 0;
  for (const char* cursor = line + 1; *cursor != '\0' && *cursor != '*'; ++cursor) {
    if (bodyLength + 1 >= sizeof(body)) {
      return false;
    }
    body[bodyLength++] = *cursor;
  }
  body[bodyLength] = '\0';

  if (nmeaSentenceTypeMatches(body, "GGA")) {
    return parseGgaSentence(body, outSentence);
  }
  if (nmeaSentenceTypeMatches(body, "RMC")) {
    return parseRmcSentence(body, outSentence);
  }
  if (nmeaSentenceTypeMatches(body, "GLL")) {
    return parseGllSentence(body, outSentence);
  }
  if (nmeaSentenceTypeMatches(body, "GSA")) {
    return parseGsaSentence(body, outSentence);
  }
  if (nmeaSentenceTypeMatches(body, "ZDA")) {
    return parseZdaSentence(body, outSentence);
  }
  return false;
}

bool nmeaSentenceTypeMatches(const char* body, const char* sentenceType) {
  if (body == nullptr || sentenceType == nullptr) {
    return false;
  }
  // Match the suffix of the header so every talker (GP, GN, GL, GA, BD) works.
  const char* firstComma = std::strchr(body, ',');
  const size_t headerLength = (firstComma != nullptr) ? static_cast<size_t>(firstComma - body) : std::strlen(body);
  const size_t typeLength = std::strlen(sentenceType);
  return headerLength >= typeLength &&
      std::strncmp(body + headerLength - typeLength, sentenceType, typeLength) == 0;
}

void tokenizeNmeaBody(char* body, NmeaFieldTokens& outTokens) {
  outTokens.fieldCount = 0;
  if (body == nullptr) {
    return;
  }
  outTokens.fields[outTokens.fieldCount++] = body;
  for (char* cursor = body; *cursor != '\0'; ++cursor) {
    if (*cursor == ',') {
      *cursor = '\0';
      if (outTokens.fieldCount >= NmeaFieldTokens::kMaxFields) {
        return;
      }
      outTokens.fields[outTokens.fieldCount++] = cursor + 1;
    }
  }
}

const char* nmeaFieldAt(const NmeaFieldTokens& tokens, size_t fieldIndex) {
  return (fieldIndex < tokens.fieldCount) ? tokens.fields[fieldIndex] : nullptr;
}

bool parseNmeaCoordinateDeg(const char* field, int degreeDigits, double& coordinateDeg) {
  if (isFieldEmpty(field) || static_cast<int>(std::strlen(field)) <= degreeDigits) {
    return false;
  }
  long degrees = 0;
  for (int index = 0; index < degreeDigits; ++index) {
    if (!isAsciiDigit(field[index])) {
      return false;
    }
    degrees = degrees * 10 + (field[index] - '0');
  }

  // strtod would also accept signs, whitespace, "inf" and hex; NMEA minutes
  // are always "mm.mmmm", so require a leading digit.
  const char* minutesField = field + degreeDigits;
  if (!isAsciiDigit(minutesField[0])) {
    return false;
  }
  char* end = nullptr;
  const double minutes = std::strtod(minutesField, &end);
  if (end == nullptr || *end != '\0' || !(minutes < kMinutesPerDegree)) {
    return false;
  }

  coordinateDeg = static_cast<double>(degrees) + (minutes / kMinutesPerDegree);
  return true;
}

bool parseNmeaLatitude(const char* field, const char* hemisphere, double& latitudeDeg) {
  if (hemisphere == nullptr || (hemisphere[0] != 'N' && hemisphere[0] != 'S') || hemisphere[1] != '\0') {
    return false;
  }
  double magnitudeDeg = 0.0;
  if (!parseNmeaCoordinateDeg(field, 2, magnitudeDeg) || magnitudeDeg > kMaxLatitudeDeg) {
    return false;
  }
  latitudeDeg = (hemisphere[0] == 'S') ? -magnitudeDeg : magnitudeDeg;
  return true;
}

bool parseNmeaLongitude(const char* field, const char* hemisphere, double& longitudeDeg) {
  if (hemisphere == nullptr || (hemisphere[0] != 'E' && hemisphere[0] != 'W') || hemisphere[1] != '\0') {
    return false;
  }
  double magnitudeDeg = 0.0;
  if (!parseNmeaCoordinateDeg(field, 3, magnitudeDeg) || magnitudeDeg > kMaxLongitudeDeg) {
    return false;
  }
  longitudeDeg = (hemisphere[0] == 'W') ? -magnitudeDeg : magnitudeDeg;
  return true;
}

bool parseNmeaFloatField(const char* field, float& value) {
  if (isFieldEmpty(field)) {
    return false;
  }
  char* end = nullptr;
  const float parsed = std::strtof(field, &end);
  if (end == nullptr || *end != '\0' || !std::isfinite(parsed)) {
    return false;
  }
  value = parsed;
  return true;
}

bool parseNmeaIntField(const char* field, int& value) {
  if (isFieldEmpty(field)) {
    return false;
  }
  char* end = nullptr;
  const long parsed = std::strtol(field, &end, 10);
  if (end == nullptr || *end != '\0') {
    return false;
  }
  value = static_cast<int>(parsed);
  return true;
}

bool parseNmeaUtcTimeField(
    const char* field,
    uint8_t& hour,
    uint8_t& minute,
    uint8_t& second,
    uint16_t& millisecond) {
  if (isFieldEmpty(field) || std::strlen(field) < 6) {
    return false;
  }

  char buffer[16] = {};
  std::snprintf(buffer, sizeof(buffer), "%s", field);
  char* fraction = std::strchr(buffer, '.');
  if (fraction != nullptr) {
    *fraction++ = '\0';
  }
  if (std::strlen(buffer) < 6) {
    return false;
  }
  for (size_t index = 0; index < 6; ++index) {
    if (!isAsciiDigit(buffer[index])) {
      return false;
    }
  }

  const int parsedHour = (buffer[0] - '0') * 10 + (buffer[1] - '0');
  const int parsedMinute = (buffer[2] - '0') * 10 + (buffer[3] - '0');
  const int parsedSecond = (buffer[4] - '0') * 10 + (buffer[5] - '0');
  // 60 is legal: a leap second.
  if (parsedHour > 23 || parsedMinute > 59 || parsedSecond > 60) {
    return false;
  }

  uint16_t parsedMillisecond = 0;
  if (fraction != nullptr && *fraction != '\0') {
    int scale = 100;
    while (*fraction != '\0' && scale > 0) {
      if (!isAsciiDigit(*fraction)) {
        return false;
      }
      parsedMillisecond = static_cast<uint16_t>(parsedMillisecond + ((*fraction - '0') * scale));
      scale /= 10;
      ++fraction;
    }
  }

  hour = static_cast<uint8_t>(parsedHour);
  minute = static_cast<uint8_t>(parsedMinute);
  second = static_cast<uint8_t>(parsedSecond);
  millisecond = parsedMillisecond;
  return true;
}

bool parseNmeaRmcDateField(const char* field, uint16_t& year, uint8_t& month, uint8_t& day) {
  if (isFieldEmpty(field) || std::strlen(field) != 6) {
    return false;
  }
  for (size_t index = 0; index < 6; ++index) {
    if (!isAsciiDigit(field[index])) {
      return false;
    }
  }

  const int parsedDay = (field[0] - '0') * 10 + (field[1] - '0');
  const int parsedMonth = (field[2] - '0') * 10 + (field[3] - '0');
  const int parsedYear = (field[4] - '0') * 10 + (field[5] - '0');
  if (parsedDay <= 0 || parsedDay > 31 || parsedMonth <= 0 || parsedMonth > 12) {
    return false;
  }

  day = static_cast<uint8_t>(parsedDay);
  month = static_cast<uint8_t>(parsedMonth);
  // Two-digit RMC year: 80-99 -> 19xx (GPS epoch is 1980), else 20xx.
  year = static_cast<uint16_t>((parsedYear >= 80) ? (1900 + parsedYear) : (2000 + parsedYear));
  return true;
}

uint64_t nmeaUtcToUnixEpochNs(
    uint16_t year,
    uint8_t month,
    uint8_t day,
    uint8_t hour,
    uint8_t minute,
    uint8_t second,
    uint16_t millisecond) {
  const int64_t days = daysFromCivil(year, month, day);
  const uint64_t seconds = static_cast<uint64_t>(days) * 86400ULL +
      static_cast<uint64_t>(hour) * 3600ULL +
      static_cast<uint64_t>(minute) * 60ULL +
      static_cast<uint64_t>(second);
  return seconds * kNsPerSecond + static_cast<uint64_t>(millisecond) * kNsPerMillisecond;
}

}  // namespace mmpr
