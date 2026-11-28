// Host tests for mmpr/NmeaSentenceParse: GGA/RMC/GLL/GSA/ZDA field parsing,
// hemisphere signs, no-fix sentences, checksum rejection and double-precision
// coordinate round trip.
#include "mmpr/NmeaSentenceParse.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

int failures = 0;

void check(bool value, const char* label) {
  if (!value) {
    ++failures;
    std::printf("FAIL %s\n", label);
  }
}

constexpr double kMetersPerDegreeLatitude = 111320.0;
constexpr double kCentimeterM = 0.01;

// Wraps a sentence body as "$<body>*hh" with a correct XOR checksum.
std::string withChecksum(const std::string& body) {
  uint8_t checksum = 0;
  for (char character : body) {
    checksum ^= static_cast<uint8_t>(character);
  }
  char suffix[4] = {};
  std::snprintf(suffix, sizeof(suffix), "*%02X", checksum);
  return "$" + body + suffix;
}

// Encodes decimal degrees as NMEA ddmm.mmmmmmm / dddmm.mmmmmmm + hemisphere.
std::string encodeCoordinate(double decimalDeg, int degreeDigits, char positiveHemisphere, char negativeHemisphere) {
  const double magnitudeDeg = std::fabs(decimalDeg);
  const int wholeDegrees = static_cast<int>(magnitudeDeg);
  const double minutes = (magnitudeDeg - wholeDegrees) * 60.0;
  char buffer[32] = {};
  std::snprintf(
      buffer,
      sizeof(buffer),
      "%0*d%010.7f,%c",
      degreeDigits,
      wholeDegrees,
      minutes,
      decimalDeg < 0.0 ? negativeHemisphere : positiveHemisphere);
  return buffer;
}

void testChecksum() {
  // Canonical NMEA example sentence.
  const char* valid = "$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47";
  check(mmpr::validateNmeaChecksum(valid), "canonical GGA checksum validates");
  check(!mmpr::validateNmeaChecksum("$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*48"),
        "wrong checksum rejected");
  check(!mmpr::validateNmeaChecksum("$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,"),
        "missing checksum rejected");
  check(!mmpr::validateNmeaChecksum("$GPGGA,1*4"), "truncated checksum rejected");
  check(!mmpr::validateNmeaChecksum("GPGGA,123519*47"), "missing $ rejected");

  mmpr::ParsedNmeaSentence parsed;
  check(!mmpr::parseNmeaSentence("$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*00", parsed),
        "parse refuses bad checksum");
  check(!parsed.hasFix, "bad checksum leaves no fix");
}

void testGgaNorthEast() {
  mmpr::ParsedNmeaSentence parsed;
  const bool ok =
      mmpr::parseNmeaSentence("$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47", parsed);
  check(ok, "GGA parses");
  check(parsed.isGgaSentence, "GGA flagged as GGA");
  check(parsed.hasFix && parsed.hasLocation, "GGA has fix");
  check(std::fabs(parsed.latitudeDeg - (48.0 + 7.038 / 60.0)) < 1e-12, "GGA latitude");
  check(std::fabs(parsed.longitudeDeg - (11.0 + 31.0 / 60.0)) < 1e-12, "GGA longitude");
  check(parsed.hasAltitude && std::fabs(parsed.altitudeMslM - 545.4f) < 1e-3f, "GGA altitude");
  check(parsed.hasGgaFixQuality && parsed.ggaFixQuality == 1, "GGA fix quality");
  check(parsed.hasSatellitesUsed && parsed.satellitesUsed == 8, "GGA satellites used");
  check(parsed.hasHorizontalDilution && std::fabs(parsed.horizontalDilutionOfPrecision - 0.9f) < 1e-6f, "GGA HDOP");
  check(!parsed.hasUtcDateTime, "GGA alone carries no date");
}

void testGgaSouthWest() {
  mmpr::ParsedNmeaSentence parsed;
  const std::string line =
      withChecksum("GNGGA,031500.00,3351.4500,S,15112.6000,W,2,12,0.62,-12.3,M,22.1,M,,");
  check(mmpr::parseNmeaSentence(line.c_str(), parsed), "southern/western GGA parses");
  check(std::fabs(parsed.latitudeDeg - -(33.0 + 51.45 / 60.0)) < 1e-12, "south latitude is negative");
  check(std::fabs(parsed.longitudeDeg - -(151.0 + 12.6 / 60.0)) < 1e-12, "west longitude is negative");
  check(parsed.ggaFixQuality == 2 && parsed.satellitesUsed == 12, "GN talker DGPS quality + 12 sats");
  check(parsed.hasAltitude && std::fabs(parsed.altitudeMslM - -12.3f) < 1e-3f, "negative altitude kept");
}

void testGgaNoFix() {
  mmpr::ParsedNmeaSentence parsed;
  const std::string line = withChecksum("GPGGA,123519,,,,,0,03,25.5,,,,,,");
  check(mmpr::parseNmeaSentence(line.c_str(), parsed), "no-fix GGA is a valid sentence");
  check(!parsed.hasFix && !parsed.hasLocation, "no-fix GGA has no fix");
  check(parsed.hasFixDimension && parsed.fixDimension == 0, "no-fix GGA states dimension 0");
  check(parsed.hasGgaFixQuality && parsed.ggaFixQuality == 0, "no-fix GGA quality 0");
  check(parsed.hasSatellitesUsed && parsed.satellitesUsed == 3, "no-fix GGA still reports satellites");
  check(parsed.hasHorizontalDilution && std::fabs(parsed.horizontalDilutionOfPrecision - 25.5f) < 1e-4f,
        "no-fix GGA still reports HDOP");

  mmpr::ParsedNmeaSentence allEmpty;
  const std::string emptyLine = withChecksum("GPGGA,,,,,,,,,,,,,,");
  check(mmpr::parseNmeaSentence(emptyLine.c_str(), allEmpty), "all-empty GGA is a valid no-fix sentence");
  check(!allEmpty.hasFix && allEmpty.hasFixDimension, "all-empty GGA is no-fix");
  check(!allEmpty.hasGgaFixQuality && !allEmpty.hasSatellitesUsed && !allEmpty.hasHorizontalDilution,
        "all-empty GGA reports no quality fields");
}

void testGgaMalformedLocation() {
  mmpr::ParsedNmeaSentence parsed;
  const std::string emptyLatitude = withChecksum("GPGGA,123519,,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,");
  check(!mmpr::parseNmeaSentence(emptyLatitude.c_str(), parsed), "fix quality with empty latitude rejected");
  mmpr::ParsedNmeaSentence badHemisphere;
  const std::string hemisphereLine = withChecksum("GPGGA,123519,4807.038,X,01131.000,E,1,08,0.9,545.4,M,46.9,M,,");
  check(!mmpr::parseNmeaSentence(hemisphereLine.c_str(), badHemisphere), "invalid hemisphere rejected");
  mmpr::ParsedNmeaSentence badMinutes;
  const std::string minutesLine = withChecksum("GPGGA,123519,4867.000,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,");
  check(!mmpr::parseNmeaSentence(minutesLine.c_str(), badMinutes), "minutes >= 60 rejected");
}

void testRmc() {
  mmpr::ParsedNmeaSentence parsed;
  const char* line = "$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*6A";
  check(mmpr::parseNmeaSentence(line, parsed), "canonical RMC parses");
  check(parsed.hasFix && parsed.fixDimension == 2, "active RMC is a 2D fix");
  check(!parsed.isGgaSentence && !parsed.hasSatellitesUsed, "RMC carries no GGA quality");
  check(std::fabs(parsed.latitudeDeg - (48.0 + 7.038 / 60.0)) < 1e-12, "RMC latitude");
  check(parsed.hasUtcDateTime && parsed.year == 1994 && parsed.month == 3 && parsed.day == 23 &&
            parsed.hour == 12 && parsed.minute == 35 && parsed.second == 19,
        "RMC date/time");

  mmpr::ParsedNmeaSentence southWest;
  const std::string southWestLine =
      withChecksum("GNRMC,235959.250,A,0000.5000,S,00030.0000,W,0.0,0.0,281126,,,A");
  check(mmpr::parseNmeaSentence(southWestLine.c_str(), southWest), "south/west RMC parses");
  check(std::fabs(southWest.latitudeDeg - -(0.5 / 60.0)) < 1e-12, "RMC south latitude near equator");
  check(std::fabs(southWest.longitudeDeg - -0.5) < 1e-12, "RMC west longitude near meridian");
  check(southWest.millisecond == 250 && southWest.year == 2026, "RMC fractional seconds and 20xx year");

  mmpr::ParsedNmeaSentence voidStatus;
  const std::string voidLine = withChecksum("GPRMC,123519,V,,,,,,,230394,,,N");
  check(mmpr::parseNmeaSentence(voidLine.c_str(), voidStatus), "void RMC is a valid sentence");
  check(!voidStatus.hasFix && voidStatus.hasFixDimension && voidStatus.fixDimension == 0, "void RMC is no-fix");
}

void testGllGsaZdaAndUnsupported() {
  mmpr::ParsedNmeaSentence gll;
  const std::string gllLine = withChecksum("GPGLL,4916.45,N,12311.12,W,225444,A,A");
  check(mmpr::parseNmeaSentence(gllLine.c_str(), gll), "GLL parses");
  check(gll.hasFix && std::fabs(gll.longitudeDeg - -(123.0 + 11.12 / 60.0)) < 1e-12, "GLL west longitude");

  mmpr::ParsedNmeaSentence gsa;
  const std::string gsaLine = withChecksum("GNGSA,A,3,04,05,,09,12,,,24,,,,,2.5,1.3,2.1");
  check(mmpr::parseNmeaSentence(gsaLine.c_str(), gsa), "GSA parses");
  check(gsa.hasGsaFixType && gsa.gsaFixType == 3 && !gsa.hasFixDimension, "GSA 3D type without no-fix reset");

  mmpr::ParsedNmeaSentence zda;
  const std::string zdaLine = withChecksum("GPZDA,201530.00,04,07,2026,00,00");
  check(mmpr::parseNmeaSentence(zdaLine.c_str(), zda), "ZDA parses");
  check(zda.hasUtcDateTime && zda.year == 2026 && zda.month == 7 && zda.day == 4, "ZDA date");
  check(mmpr::nmeaUtcToUnixEpochNs(2026, 7, 4, 20, 15, 30, 0) == 1783196130ULL * 1000000000ULL,
        "ZDA UTC converts to unix epoch");

  mmpr::ParsedNmeaSentence unsupported;
  const std::string vtgLine = withChecksum("GPVTG,054.7,T,034.4,M,005.5,N,010.2,K");
  check(!mmpr::parseNmeaSentence(vtgLine.c_str(), unsupported), "VTG is unsupported");
}

void testHighPrecisionRoundTrip() {
  // Field-like coordinates in every quadrant, including large longitudes where
  // f32 steps are ~1 m. Seven decimal minutes = 0.19 mm resolution on wire.
  const double coordinates[][2] = {
      {47.6062095, -122.3320708},
      {-33.8567844, 151.2152967},
      {-54.8019121, -68.3029511},
      {64.1265206, 179.9999987},
      {0.0000013, -0.0000021},
      {89.9999999, -179.9999999},
      // Off the 7-decimal-minute grid: exercises on-wire rounding (<= 0.09 mm).
      {37.42199871234567, -122.08405749876543},
      {-12.04637512345678, 177.76543219876543},
  };
  double worstErrorM = 0.0;
  double worstFloatErrorM = 0.0;
  for (const auto& coordinate : coordinates) {
    const double latitudeDeg = coordinate[0];
    const double longitudeDeg = coordinate[1];
    const std::string line = withChecksum(
        "GPGGA,000000.00," + encodeCoordinate(latitudeDeg, 2, 'N', 'S') + "," +
        encodeCoordinate(longitudeDeg, 3, 'E', 'W') + ",4,20,0.5,100.0,M,0.0,M,,");
    mmpr::ParsedNmeaSentence parsed;
    if (!mmpr::parseNmeaSentence(line.c_str(), parsed) || !parsed.hasFix) {
      check(false, line.c_str());
      continue;
    }
    // Longitude metres scale with cos(lat); the equatorial bound is the
    // conservative one.
    const double latitudeErrorM = std::fabs(parsed.latitudeDeg - latitudeDeg) * kMetersPerDegreeLatitude;
    const double longitudeErrorM = std::fabs(parsed.longitudeDeg - longitudeDeg) * kMetersPerDegreeLatitude;
    worstErrorM = std::fmax(worstErrorM, std::fmax(latitudeErrorM, longitudeErrorM));
    const double floatLongitudeErrorM =
        std::fabs(static_cast<double>(static_cast<float>(parsed.longitudeDeg)) - longitudeDeg) *
        kMetersPerDegreeLatitude;
    worstFloatErrorM = std::fmax(worstFloatErrorM, floatLongitudeErrorM);
  }
  check(worstErrorM < kCentimeterM, "double coordinates round trip under 1 cm");
  // Documents why the f32 header alone is not enough.
  check(worstFloatErrorM > kCentimeterM, "f32 coordinates lose more than 1 cm (reason for 0x0080)");
  std::printf("high-precision round trip: worst double %.3g m, worst f32 %.3f m\n", worstErrorM, worstFloatErrorM);
}

}  // namespace

int main() {
  testChecksum();
  testGgaNorthEast();
  testGgaSouthWest();
  testGgaNoFix();
  testGgaMalformedLocation();
  testRmc();
  testGllGsaZdaAndUnsupported();
  testHighPrecisionRoundTrip();
  if (failures == 0) {
    std::printf("nmea_sentence_parse: all checks passed\n");
  }
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
