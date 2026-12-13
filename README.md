# YOLO Print farm Management

## Raspberry Pi OS

64-bit desktop • Python 3.10–3.13 • USB webcam • Feetech STS3215

```sh
sudo apt update
sudo apt install -y git python3-venv python3-tk libgl1
git clone https://github.com/sms-music/print-farm-ai.git
cd print-farm-ai
python3 teach.py
```

The first launch installs Python packages into `.venv`. Run as your desktop user.

## Teach

Use the arrows to aim. Wait for the gimbal to settle, then select **Save 1**, **Save 2** or **Save 3** for the printer in view. Save all three and select **Done**. To change one position, run `python3 teach.py` again and save that number.

## Run

```sh
python3 run.py
```

Clear the sweep and leave cable slack. **Start** visits printers 1, 2 and 3 in order. **Stop** pauses the scan. **Q** closes the window.

| Display | Result |
|---|---|
| GOOD | No defect detected above the threshold |
| BAD | Detected defect with a box and confidence |
| CHECK VIEW | Dark, blank or inconsistent frames |

## Commands

| Command | Action |
|---|---|
| `python3 run.py --check` | Load the model without opening the camera or motors |
| `python3 start.py` | Update a clean clone from main and run |
| `python3 run.py` | Run the local version |

## Hardware

| Setting | Value |
|---|---|
| Pan / tilt IDs | 1 / 2 |
| Serial port | `/dev/ttyUSB0` at 115200 baud |
| Camera | 0 |
| Encoder center | 2048 |
| Travel from center | Pan ±60°, tilt ±24.6° |
| Local positions | `print_farm_angles.json` |

Set `PRINT_PORT` or `PRINT_CAMERA` to override the device defaults. Both servos must already have position mode and torque enabled.

## Files

- [best.pt](best.pt) • YOLO11 • spaghetti, stringing, zits • [model license notice](MODEL-LICENSE.txt)
- [Feetech SDK](https://github.com/ftservo/FTServo_Python/tree/9e6e342f6011dc727ba7144fc835bca5357b3ca9/scservo_sdk) • [MIT](scservo_sdk/LICENSE)
