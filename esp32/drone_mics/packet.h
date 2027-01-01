// The blocks of sound that go over USB. Plain C++, so it can also be tested on
// a computer (tests/test_array_usb.py). Read by src/ml_project/array_usb.py.
//
// Little-endian, one block = 16 ms:
//   "DRN4"  version u8  channels u8  frames u16  number u32  clipped u16  status u16
//   frames x channels samples, i16, in the order A1 A2 B1 B2
//   CRC-32 of everything before it, u32
#pragma once
#include <stdint.h>
#include <string.h>

constexpr int CHANNELS = 4, FRAMES = 256, RATE = 16000;
constexpr uint8_t VERSION = 1;
constexpr uint16_t PAIR_A_FAILED = 1, PAIR_B_FAILED = 2;

// The microphones give 24 bits at the top of a 32-bit word. Keeping the top 16
// would leave quiet outdoor sound (about 40 dB) at the level of rounding, so
// 4 bits more are kept: 24 dB louder, and still no clipping below about 96 dB.
constexpr int SHIFT = 12;

struct __attribute__((packed)) Packet {
  char magic[4];
  uint8_t version, channels;
  uint16_t frames;
  uint32_t number;
  uint16_t clipped, status;
  int16_t samples[FRAMES][CHANNELS];
  uint32_t crc;
};
static_assert(sizeof(Packet) == 16 + 2 * FRAMES * CHANNELS + 4, "packet layout");

inline uint32_t crc32(const uint8_t *p, size_t n) {
  static uint32_t table[256];
  if (!table[1])
    for (uint32_t i = 0; i < 256; i++) {
      uint32_t c = i;
      for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      table[i] = c;
    }
  uint32_t c = 0xFFFFFFFFu;
  while (n--) c = table[(c ^ *p++) & 0xFF] ^ (c >> 8);
  return ~c;
}

inline int16_t convert(int32_t raw, uint16_t &clipped) {
  int32_t v = raw >> SHIFT;
  if (v > 32767) { clipped++; return 32767; }
  if (v < -32768) { clipped++; return -32768; }
  return (int16_t)v;
}

// a and b: FRAMES x (left, right) as the two audio ports deliver them.
inline void fill(Packet &p, uint32_t number, const int32_t *a, const int32_t *b, uint16_t status) {
  memcpy(p.magic, "DRN4", 4);
  p.version = VERSION;
  p.channels = CHANNELS;
  p.frames = FRAMES;
  p.number = number;
  p.status = status;
  uint16_t clipped = 0;
  for (int i = 0; i < FRAMES; i++) {
    p.samples[i][0] = convert(a[2 * i], clipped);      // A1: L/R to -
    p.samples[i][1] = convert(a[2 * i + 1], clipped);  // A2: L/R to +
    p.samples[i][2] = convert(b[2 * i], clipped);      // B1: L/R to -
    p.samples[i][3] = convert(b[2 * i + 1], clipped);  // B2: L/R to +
  }
  p.clipped = clipped;
  p.crc = crc32((const uint8_t *)&p, sizeof(Packet) - 4);
}
