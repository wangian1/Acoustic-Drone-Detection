# The microphone box and the laptop

```
4 microphones → ESP32 → USB cable → laptop (detector, direction, compass on the screen)
```

Works on Windows and Mac. The laptop must stay on and awake; it also powers the box. Internet is only needed to install.

## 1. Put the program on the ESP32 (once)

1. Install the [Arduino IDE](https://www.arduino.cc/en/software). In *Boards Manager*, install **esp32** by Espressif (tested with 4.0.0).
2. Open `esp32/drone_mics/drone_mics.ino`. The wiring is described at the top.
3. In the *Tools* menu choose:
   - Board: **ESP32S3 Dev Module**
   - USB CDC On Boot: **Enabled**
   - USB Mode: **Hardware CDC and JTAG**
   - Flash Size: **16MB**
4. Connect the port marked **OTG**, choose it under *Port*, and press *Upload*. If it is not found, hold BOOT, tap RST, let go of BOOT, and try again.

The light on the board: blue = nobody is reading, green = sending, red = a pair of microphones does not deliver.

## 2. Start it on the laptop

1. Install [Python](https://www.python.org/downloads/) 3.11 or newer.
2. Get the files: on the computer with this project run `python3 laptop/pack.py`, copy `drone-finder.zip` to the laptop and unpack it. A copy of the whole project works too.
3. Plug in the box, at the port marked **OTG**. Close the Arduino IDE's Serial Monitor: only one program can use the port.
4. Double-click `laptop/start.bat` (Windows) or `laptop/start.command` (Mac). If a Mac refuses, type `python3 ` in Terminal, drag `start.py` into the window and press Enter.

The compass opens in the browser. The page comes from the laptop itself, and no other device can open it.

## 3. First tests, without a drone

1. **Tap** beside each microphone: the right bar (A1, A2, B1, B2) must jump.
2. Press **Follow any sound**, play music from a phone and walk around the box. The arrow must follow you.
3. **Set the alert level for these microphones**, with at least 30 minutes of sound without a drone, where you will use the box. Stop the program first, then type in a terminal, in the `drone-finder` folder:
   - Windows: `laptop\start.bat --calibrate 45`
   - Mac: `laptop/start.command --calibrate 45`

   Unpacking a newer version over it brings back the original level, so do this again afterwards.

## The compass

Directions count from the arrow on the box: in front, to the right, behind, to the left. To get north, east, south and west, type in which way that arrow points (a phone's Compass app shows it). Do this again when you move the box. Turning the laptop changes nothing.

## If something is wrong

- **"No microphone box"**: wrong port on the board (use OTG), a cable that only charges, or the Arduino Serial Monitor is open.
- **Port not found by itself**: add it, for example `laptop\start.bat --usb COM5`.
- Without the box, `scripts/fake_box.py` plays a recording as if it came from one (Linux and Mac).
