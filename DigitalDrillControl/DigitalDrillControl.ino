// File: DigitalDrillControl.ino

#include <Arduino.h>

constexpr uint8_t PIN_PWM = 9;
constexpr uint8_t PIN_DIR = 8;

/*
User Adjustable Variables
*/
constexpr uint8_t  RUN_SPEED = 80;  // 0–255

void stopMotor() {
    analogWrite(PIN_PWM, 0);
}

void runMotor(uint8_t speed) {
    analogWrite(PIN_PWM, speed);
}

void setup() {
    pinMode(PIN_PWM, OUTPUT);
    pinMode(PIN_DIR, OUTPUT);

    digitalWrite(PIN_DIR, HIGH);  // Set fixed direction
    stopMotor();

    Serial.begin(9600);
    Serial.println("[ARDUINO] Ready — waiting for commands");
}

void loop() {
    if (Serial.available() > 0) {
        char cmd = Serial.read();
        if (cmd == '1') {
            runMotor(RUN_SPEED);
            Serial.println("[ARDUINO] Motor ON");
        } else if (cmd == '0') {
            stopMotor();
            Serial.println("[ARDUINO] Motor OFF");
        }
    }
}
