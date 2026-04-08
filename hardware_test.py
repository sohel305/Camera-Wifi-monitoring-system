import cv2
import serial
import time
import sys
import glob

def check_serial():
    print("\n--- Checking ESP32 Serial Connection ---")
    ports = glob.glob('/dev/ttyUSB*')
    if not ports:
        print("[X] No /dev/ttyUSB detected. is ESP32 plugged in and passed through to VM?")
        return False
    
    port = ports[0]
    print(f"[*] Found Serial Port: {port}")
    
    try:
        # Open serial port (standard baudrate for boot logs)
        ser = serial.Serial(port, 115200, timeout=1)
        print(f"[*] Successfully opened {port}")
        
        # Read a few lines
        print("[*] Reading 5 lines of output (might be empty if no firmware):")
        for i in range(5):
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if line:
                print(f"    Line {i+1}: {line}")
            else:
                print(f"    Line {i+1}: <empty>")
        ser.close()
        return True
    except Exception as e:
        print(f"[X] Error opening serial port: {e}")
        return False

def check_webcam():
    print("\n--- Checking Webcam Connection ---")
    # Try indices 0 to 3
    for i in range(4):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            print(f"[*] Found Camera at index {i}")
            ret, frame = cap.read()
            if ret:
                h, w = frame.shape[:2]
                print(f"    Resolution: {w}x{h}")
                cv2.imwrite(f"test_camera_index_{i}.jpg", frame)
                print(f"    Saved 'test_camera_index_{i}.jpg'")
                cap.release()
                return True
            else:
                print(f"    [!] Opened index {i} but failed to read frame.")
                cap.release()
    
    print("[X] No working camera found. Is Webcam passed through to VM?")
    return False

if __name__ == "__main__":
    print("=== Hardware Verification Script ===")
    
    serial_ok = check_serial()
    webcam_ok = check_webcam()
    
    print("\n=== Summary ===")
    print(f"ESP32 Serial: {'PASSED' if serial_ok else 'FAILED'}")
    print(f"Webcam      : {'PASSED' if webcam_ok else 'FAILED'}")
    
    if serial_ok and webcam_ok:
        print("\n[SUCCESS] System is ready for Phase 2!")
    else:
        print("\n[WARNING] Please fix the issues before proceeding.")
