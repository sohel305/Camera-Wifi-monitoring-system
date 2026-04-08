# Firmware Flashing Instructions

## 1. Download Firmware
We need the ESP32 CSI firmware. Since we are using standard tools, we will use the active project `steven-mh/esp32-csi-tool`.

Run these commands in your Kali terminal:

```bash
# Clone the repository
git clone https://github.com/steven-mh/esp32-csi-tool.git
cd esp32-csi-tool
```

## 2. Flash the ESP32
Ensure your ESP32 is connected and visible at `/dev/ttyUSB0`.

```bash
# Navigate to the pre-built binaries (if available) or build it. 
# For now, let's assume we build it or use a pre-built standard csi firmware.
# Make sure you are in the python environment (source ../venv/bin/activate)

# Erase Flash first
esptool.py --chip esp32 --port /dev/ttyUSB0 erase_flash

# Flash the firmware
# Note: You might need to adjust the path to where the .bin file is.
# If you don't have a binary, you'll need to install ESP-IDF, which is huge.
# ALTERNATIVE: Use the Python-based CSI capture if available, but usually C firmware is needed.
```

## 3. Alternative (Quick Start)
If you don't want to compile from source, you can try flashing a known working binary if you have one.
If NOT, we will proceed with the **Active CSI** approach or **Passive Sniffer** using a simple Arduino sketch later.

**For this step, please just confirm `esptool.py` creates a connection.**
Run:
```bash
esptool.py --chip esp32 --port /dev/ttyUSB0 chip_id
```
If this works, we are good to go.
