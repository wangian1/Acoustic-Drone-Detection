// Four INMP441 microphones on an ESP32-S3, sent to a laptop over USB.
//
// The board only records and sends; all detection happens on the laptop.
//
//   GPIO 4  SCK  clock, all four microphones
//   GPIO 5  WS   left/right signal, all four
//   GPIO 7  SD   A1 (L/R to -) and A2 (L/R to +)
//   GPIO 6  SD   B1 (L/R to -) and B2 (L/R to +)
//
// Arduino settings (Tools menu): board "ESP32S3 Dev Module",
// "USB CDC On Boot: Enabled", "USB Mode: Hardware CDC and JTAG", Flash 16MB.
// Afterwards the cable to the laptop goes in the port marked OTG.
//
// Light on the board: blue = nobody is reading, green = sending,
// red = a pair of microphones does not deliver.
#include <Arduino.h>
#include "microphones.h"
#include "packet.h"

#if !ARDUINO_USB_CDC_ON_BOOT || !ARDUINO_USB_MODE
#error "Tools menu: set 'USB CDC On Boot' to Enabled and 'USB Mode' to Hardware CDC and JTAG"
#endif

constexpr int WAITING = 16;                    // blocks that can wait for USB: a quarter of a second

static Packet packets[WAITING];
static QueueHandle_t empty, full;              // packets to fill, packets to send
static volatile uint16_t lastStatus = 0;

static void record(void *) {
  static int32_t a[FRAMES * 2], b[FRAMES * 2];
  for (uint32_t number = 0;; number++) {
    uint16_t status = 0;
    size_t got = 0;
    if (i2s_channel_read(portA, a, sizeof a, &got, 100) != ESP_OK || got != sizeof a) {
      memset(a, 0, sizeof a);
      status |= PAIR_A_FAILED;
    }
    if (i2s_channel_read(portB, b, sizeof b, &got, 100) != ESP_OK || got != sizeof b) {
      memset(b, 0, sizeof b);
      status |= PAIR_B_FAILED;
    }
    lastStatus = status;
    Packet *p;
    // If the laptop is not keeping up, blocks are dropped here. Their numbers are
    // missing from the stream, so the laptop knows.
    if (xQueueReceive(empty, &p, 0) == pdTRUE) {
      fill(*p, number, a, b, status);
      xQueueSend(full, &p, 0);
    }
  }
}

void setup() {
  Serial.setTxBufferSize(2 * sizeof(Packet));
  Serial.begin(115200);                        // the number means nothing over USB
  empty = xQueueCreate(WAITING, sizeof(Packet *));
  full = xQueueCreate(WAITING, sizeof(Packet *));
  for (Packet &p : packets) {
    Packet *q = &p;
    xQueueSend(empty, &q, 0);
  }
  startMicrophones();
  xTaskCreatePinnedToCore(record, "record", 4096, NULL, 20, NULL, 1);
}

void loop() {
  static int shown = -1;
  Packet *p;
  int light = 0;
  if (xQueueReceive(full, &p, pdMS_TO_TICKS(200)) == pdTRUE) {
    bool sent = Serial && Serial.write((const uint8_t *)p, sizeof(Packet)) == sizeof(Packet);
    xQueueSend(empty, &p, 0);
    light = sent;
  }
  if (lastStatus) light = 2;
  if (light != shown) {
    shown = light;
    rgbLedWrite(LIGHT, light == 2 ? 20 : 0, light == 1 ? 8 : 0, light == 0 ? 20 : 0);
  }
}
