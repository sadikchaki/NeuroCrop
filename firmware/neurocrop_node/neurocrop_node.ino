// NeuroCrop sensor node (one per zone). ESP32 DevKit V1 + DHT22 + capacitive
// soil moisture v1.2 + MH-Z19B CO2. Prints one JSON line every SAMPLE_MS on
// USB serial (115200 baud); the laptop (neurocrop_live.py) timestamps it,
// converts soil_raw with the per-zone calibration in neurocrop_config.json,
// validates and runs the models. Sensing only: no actuator pins are driven.
//
// Wiring (see docs/hardware.md):
//   DHT22   VCC->3V3  DATA->GPIO4 (+10k pull-up to 3V3)  GND->GND
//   Soil    VCC->3V3  AOUT->GPIO34 (ADC1)                GND->GND
//   MH-Z19B Vin->VIN(5V)  TX->GPIO16  RX->GPIO17         GND->GND
//
// Arduino IDE: board "ESP32 Dev Module"; library "DHT sensor library" (Adafruit)
// + its dependency "Adafruit Unified Sensor".

#include <DHT.h>

#define ZONE_ID "ZONE_1"          // change to "ZONE_2" for the second node
#define SAMPLE_MS 60000UL         // one reading per minute
#define DHT_PIN 4
#define SOIL_PIN 34
#define CO2_RX 16                 // ESP32 RX2 <- MH-Z19B TX
#define CO2_TX 17                 // ESP32 TX2 -> MH-Z19B RX
#define CO2_WARMUP_MS 180000UL    // MH-Z19B needs ~3 min after power-up

DHT dht(DHT_PIN, DHT22);
HardwareSerial co2Serial(2);
unsigned long seq = 0;
unsigned long lastSample = 0;

void co2Command(const uint8_t cmd[9]) {
  while (co2Serial.available()) co2Serial.read();  // drop stale bytes
  co2Serial.write(cmd, 9);
}

// Returns ppm, or -1 on timeout / bad checksum (sensor missing or wiring fault).
int readCO2() {
  const uint8_t req[9] = {0xFF, 0x01, 0x86, 0, 0, 0, 0, 0, 0x79};
  co2Command(req);
  uint8_t r[9];
  if (co2Serial.readBytes(r, 9) != 9 || r[0] != 0xFF || r[1] != 0x86) return -1;
  uint8_t sum = 0;
  for (int i = 1; i < 8; i++) sum += r[i];
  if ((uint8_t)(0xFF - sum + 1) != r[8]) return -1;
  return r[2] * 256 + r[3];
}

int readSoilRaw() {
  long total = 0;
  for (int i = 0; i < 16; i++) { total += analogRead(SOIL_PIN); delay(5); }
  return total / 16;
}

void setup() {
  Serial.begin(115200);
  Serial.println();  // start-up sends a stray byte; end its line so the first reading stays valid JSON
  dht.begin();
  co2Serial.begin(9600, SERIAL_8N1, CO2_RX, CO2_TX);
  co2Serial.setTimeout(500);
  // Turn off automatic baseline correction: it assumes daily exposure to
  // outdoor air and drifts indoors. Calibrate once outdoors instead (docs).
  const uint8_t abcOff[9] = {0xFF, 0x01, 0x79, 0, 0, 0, 0, 0, 0x86};
  co2Command(abcOff);
  lastSample = millis() - SAMPLE_MS;  // first reading immediately
}

void loop() {
  // Setup-time CO2 zero-point calibration: after >=20 min in fresh outdoor air,
  // type Z in the Arduino Serial Monitor. Sets the current reading to 400 ppm.
  // The reply starts with '#', so neurocrop_live.py ignores it as non-JSON.
  if (Serial.available() && Serial.read() == 'Z') {
    const uint8_t zero[9] = {0xFF, 0x01, 0x87, 0, 0, 0, 0, 0, 0x78};
    co2Command(zero);
    Serial.println("# " ZONE_ID " CO2 zero-point calibration command sent (400 ppm)");
  }
  if (millis() - lastSample < SAMPLE_MS) return;
  lastSample = millis();

  float t = dht.readTemperature();
  float h = dht.readHumidity();
  int soil = readSoilRaw();
  int co2 = readCO2();
  bool warm = millis() < CO2_WARMUP_MS;

  String err = "";
  if (isnan(t) || isnan(h)) err += "\"dht\",";
  if (co2 < 0) err += "\"co2\",";
  else if (warm) err += "\"co2_warmup\",";
  if (err.length()) err.remove(err.length() - 1);

  Serial.print("{\"zone\":\"" ZONE_ID "\",\"seq\":");
  Serial.print(seq++);
  Serial.print(",\"uptime_s\":");
  Serial.print(millis() / 1000);
  Serial.print(",\"air_temp_c\":");
  if (isnan(t)) Serial.print("null"); else Serial.print(t, 1);
  Serial.print(",\"relative_humidity_pct\":");
  if (isnan(h)) Serial.print("null"); else Serial.print(h, 1);
  Serial.print(",\"soil_raw\":");
  Serial.print(soil);
  Serial.print(",\"co2_ppm\":");
  if (co2 < 0 || warm) Serial.print("null"); else Serial.print(co2);
  Serial.print(",\"err\":[");
  Serial.print(err);
  Serial.println("]}");
}
