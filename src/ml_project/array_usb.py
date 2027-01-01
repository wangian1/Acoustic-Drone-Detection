"""Sound from the ESP32 microphone box over USB (esp32/drone_mics).

The board sends numbered blocks with a checksum; the layout is described in
esp32/drone_mics/packet.h. Needs numpy and pyserial; works on Windows, macOS
and Linux.
"""
import struct
import time
import zlib

import numpy as np
import serial
from serial.tools import list_ports

MAGIC, HEAD, VERSION, CHANNELS, RATE = b"DRN4", struct.Struct("<4sBBHIHH"), 1, 4, 16000
PAIR_NAMES = ("A1 and A2", "B1 and B2")      # bits of the status: this pair does not deliver
ESPRESSIF = 0x303A                             # USB maker number of the ESP32's own port (marked OTG)
MAX_FRAMES, MAX_FILL = 4096, RATE              # samples


def pack(number, samples, clipped=0, status=0):
    """One block, as the board makes it. samples: (frames, 4) int16. For tests and the simulator."""
    x = np.asarray(samples, "<i2")
    b = HEAD.pack(MAGIC, VERSION, x.shape[1], len(x), number & 0xFFFFFFFF, clipped, status) + x.tobytes()
    return b + struct.pack("<I", zlib.crc32(b))


class Parser:
    """Bytes in, sound out. Damaged blocks are thrown away; missing ones become silence, so time stays right."""

    def __init__(self):
        self.buf, self.expected = bytearray(), None
        self.lost = self.clipped = self.status = 0      # lost: blocks
        self.restarted = False                         # set when the sound is not a continuation; the reader clears it

    def feed(self, data):
        """Returns a list of (samples, 4) float32 arrays, -1 to 1."""
        self.buf += data
        out = []
        while True:
            i = self.buf.find(MAGIC)
            if i < 0:
                del self.buf[:max(0, len(self.buf) - len(MAGIC) + 1)]
                return out
            del self.buf[:i]
            if len(self.buf) < HEAD.size:
                return out
            _, version, channels, frames, number, clipped, status = HEAD.unpack_from(self.buf)
            if version != VERSION or channels != CHANNELS or not 0 < frames <= MAX_FRAMES:
                del self.buf[:1]                       # these four letters were part of the sound
                continue
            end = HEAD.size + 2 * channels * frames
            if len(self.buf) < end + 4:
                return out
            if zlib.crc32(self.buf[:end]) != struct.unpack_from("<I", self.buf, end)[0]:
                del self.buf[:1]
                continue
            x = np.frombuffer(bytes(self.buf[HEAD.size:end]), "<i2").reshape(frames, channels).astype(np.float32) / 32768
            del self.buf[:end + 4]
            if self.expected is not None and number != self.expected:
                missing = (number - self.expected) & 0xFFFFFFFF
                if missing * frames <= MAX_FILL:
                    self.lost += missing
                    out.append(np.zeros((missing * frames, channels), np.float32))
                else:                                  # the board started again, or a long break
                    self.restarted = True
            self.expected, self.clipped, self.status = (number + 1) & 0xFFFFFFFF, self.clipped + clipped, status
            out.append(x)


def find_port():
    """The board's USB port, or None."""
    return min((p.device for p in list_ports.comports() if p.vid == ESPRESSIF), default=None)


def open_port(path):
    s = serial.Serial(path, 115200, timeout=0.5)   # the speed means nothing over USB
    if hasattr(s, "set_buffer_size"):              # Windows: the usual 4 kB hold only 30 ms of sound
        s.set_buffer_size(rx_size=1 << 18)
    s.reset_input_buffer()
    return s


def blocks(port=None, silence=3.0, parser=None):
    """Endless stream of (sound or None, parser). None means: no box, or it has gone quiet. Reconnects by itself."""
    while True:
        p, s = parser or Parser(), None
        p.buf.clear()
        p.expected = None
        try:
            path = port or find_port()
            if path is None:
                raise OSError("not found")
            s = open_port(path)
            p.restarted, last = True, time.monotonic()
            while time.monotonic() - last < silence:
                for x in p.feed(s.read(s.in_waiting or 1)):
                    last = time.monotonic()
                    yield x, p
        except OSError:                                # includes pyserial's own errors
            pass
        finally:
            if s is not None:
                s.close()
        parser = p
        yield None, p
        time.sleep(1)
