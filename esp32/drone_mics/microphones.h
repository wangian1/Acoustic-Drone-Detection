// The two audio ports of the ESP32-S3, with two microphones on each.
#pragma once
#include <Arduino.h>
#include "driver/gpio.h"
#include "driver/i2s_std.h"
#include "esp_rom_gpio.h"
#include "soc/gpio_sig_map.h"
#include "soc/io_mux_reg.h"
#include "packet.h"

constexpr gpio_num_t SCK_PIN = GPIO_NUM_4, WS_PIN = GPIO_NUM_5, B_PIN = GPIO_NUM_6, A_PIN = GPIO_NUM_7;
constexpr int LIGHT = 48;                      // the coloured light on the board

static i2s_chan_handle_t portA, portB;

static void stop(const char *what, esp_err_t e) {
  for (;;) {                                   // wrong setup: say so instead of sending rubbish
    rgbLedWrite(LIGHT, 40, 0, 0);
    Serial.printf("ERROR %s: %s\n", what, esp_err_to_name(e));
    delay(1000);
  }
}
#define MUST(x) do { esp_err_t e = (x); if (e != ESP_OK) stop(#x, e); } while (0)

template <typename Port>                       // its type differs between versions of the ESP32 tools
static i2s_chan_handle_t openPort(Port port, i2s_role_t role, gpio_num_t clock, gpio_num_t ws, gpio_num_t data) {
  i2s_chan_config_t c = I2S_CHANNEL_DEFAULT_CONFIG(port, role);
  c.dma_desc_num = 8;
  c.dma_frame_num = FRAMES;
  i2s_chan_handle_t h;
  MUST(i2s_new_channel(&c, NULL, &h));
  i2s_std_config_t s = {
    .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(RATE),
    .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO),
    .gpio_cfg = {},
  };
  s.gpio_cfg.mclk = I2S_GPIO_UNUSED;
  s.gpio_cfg.bclk = clock;
  s.gpio_cfg.ws = ws;
  s.gpio_cfg.dout = I2S_GPIO_UNUSED;
  s.gpio_cfg.din = data;
  MUST(i2s_channel_init_std_mode(h, &s));
  gpio_set_pull_mode(data, GPIO_PULLDOWN_ONLY); // a loose data wire reads as silence, not as noise
  return h;
}

// Port A makes the clock. Port B listens to the same two pins, so all four
// microphones run in step. B is started first and waits for the first tick.
static void startMicrophones() {
  portB = openPort(I2S_NUM_1, I2S_ROLE_SLAVE, I2S_GPIO_UNUSED, I2S_GPIO_UNUSED, B_PIN);
  portA = openPort(I2S_NUM_0, I2S_ROLE_MASTER, SCK_PIN, WS_PIN, A_PIN);
  PIN_INPUT_ENABLE(IO_MUX_GPIO4_REG);         // read back our own clock; the output stays as it is
  PIN_INPUT_ENABLE(IO_MUX_GPIO5_REG);
  esp_rom_gpio_connect_in_signal(SCK_PIN, I2S1I_BCK_IN_IDX, false);
  esp_rom_gpio_connect_in_signal(WS_PIN, I2S1I_WS_IN_IDX, false);
  MUST(i2s_channel_enable(portB));
  MUST(i2s_channel_enable(portA));
}
