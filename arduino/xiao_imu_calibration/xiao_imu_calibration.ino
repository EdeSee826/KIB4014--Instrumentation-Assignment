#include <LSM6DS3.h>
#include <Wire.h>
#include <EEPROM.h>
#include <math.h>

LSM6DS3 imu(I2C_MODE, 0x6A);
constexpr int SAMPLE_COUNT = 5000;
constexpr unsigned long SAMPLE_DELAY_MS = 10;
constexpr unsigned long COLLECTION_TIMEOUT_MS = 120000;

struct CalibrationData {
  uint32_t magic;
  uint16_t version;
  int8_t accelRegX, accelRegY, accelRegZ;
  float gyroBiasX, gyroBiasY, gyroBiasZ;
};

static int8_t offsetRegister(float errorG) {
  return static_cast<int8_t>(constrain(lroundf(errorG * 1000 / 0.977f), -127L, 127L));
}

void setup() {
  Serial.begin(115200);
  while (!Serial) {
    delay(10);
  }

  pinMode(PD5, OUTPUT);
  digitalWrite(PD5, HIGH);
  delay(300);
  imu.settings.accelRange = 2;
  imu.settings.gyroRange = 500;
  imu.settings.accelSampleRate = 104;
  imu.settings.gyroSampleRate = 104;
  if (imu.begin() != 0) {
    Serial.println("IMU initialization failed.");
    return;
  }
  imu.writeRegister(0x73, 0);
  imu.writeRegister(0x74, 0);
  imu.writeRegister(0x75, 0);

  Serial.println("Place the board still and flat with raw Z near +1 g.");
  delay(3000);
  double sums[6] = {};
  int accepted = 0;
  const unsigned long start = millis();
  while (accepted < SAMPLE_COUNT && millis() - start < COLLECTION_TIMEOUT_MS) {
    const float sample[] = {
      imu.readFloatAccelX(), imu.readFloatAccelY(), imu.readFloatAccelZ(),
      imu.readFloatGyroX(), imu.readFloatGyroY(), imu.readFloatGyroZ()
    };
    const float ax = sample[0], ay = sample[1], az = sample[2];
    const float gx = sample[3], gy = sample[4], gz = sample[5];
    const float accelNorm = sqrtf(ax * ax + ay * ay + az * az);
    const float gyroNorm = sqrtf(gx * gx + gy * gy + gz * gz);
    if (isfinite(accelNorm) && isfinite(gyroNorm) &&
        fabsf(accelNorm - 1.0f) <= 0.08f && gyroNorm <= 6.0f &&
        fabsf(ax) <= 0.15f && fabsf(ay) <= 0.15f && az >= 0.85f) {
      for (int i = 0; i < 6; ++i) {
        sums[i] += sample[i];
      }
      ++accepted;
      if (accepted % 500 == 0) {
        Serial.print("Accepted samples: ");
        Serial.println(accepted);
      }
    }
    delay(SAMPLE_DELAY_MS);
  }

  if (accepted != SAMPLE_COUNT) {
    Serial.println("Calibration timed out. Check that the board is still and Z is +1 g, then reset.");
    return;
  }

  float mean[6];
  const char *labels[] = {"ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"};
  for (int i = 0; i < 6; ++i) {
    mean[i] = sums[i] / SAMPLE_COUNT;
    Serial.print(labels[i]);
    Serial.print(" = ");
    Serial.println(mean[i], 6);
  }

  // X/Y register offsets are added by the IMU. The Z offset is subtracted.
  CalibrationData cal{};
  cal.magic = 0x494D5531;
  cal.version = 1;
  cal.accelRegX = offsetRegister(-mean[0]);
  cal.accelRegY = offsetRegister(-mean[1]);
  cal.accelRegZ = offsetRegister(mean[2] - 1.0f);
  cal.gyroBiasX = mean[3];
  cal.gyroBiasY = mean[4];
  cal.gyroBiasZ = mean[5];
  EEPROM.put(0, cal);

  CalibrationData check{};
  EEPROM.get(0, check);
  Serial.print("Accelerometer offset registers X, Y, Z: ");
  Serial.print(static_cast<int>(cal.accelRegX));
  Serial.print(", ");
  Serial.print(static_cast<int>(cal.accelRegY));
  Serial.print(", ");
  Serial.println(static_cast<int>(cal.accelRegZ));
  if (check.magic == cal.magic && check.version == cal.version &&
      check.accelRegX == cal.accelRegX && check.accelRegY == cal.accelRegY &&
      check.accelRegZ == cal.accelRegZ && check.gyroBiasX == cal.gyroBiasX &&
      check.gyroBiasY == cal.gyroBiasY && check.gyroBiasZ == cal.gyroBiasZ) {
    Serial.println("Calibration complete. EEPROM read-back matched.");
  } else {
    Serial.println("EEPROM read-back failed. Save the printed values.");
  }
}

void loop() {}
