import cv2
import mediapipe as mp
import time
import json
import datetime
import numpy as np
import os
from pathlib import Path

# --- Robust Import for MediaPipe ---
try:
    from mediapipe import solutions
except ImportError:
    try:
        import mediapipe.python.solutions as solutions
    except ImportError:
        print("[ERROR] Could not import mediapipe.solutions. Please check installation.")
        exit(1)

# --- A. CONFIGURATION & CONSTANTS ---
OUTPUT_ROOT = "dataset"
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
TARGET_FPS = 30.0

# Brightness Threshold: Pure average pixel intensity (0-255)
# If avg_brightness < NV_THRESHOLD_LUM, switch to NIGHT_VISION
NV_THRESHOLD_LUM = 60.0 

# Explicit Modes
MODE_NORMAL = "normal"
MODE_NIGHT_VISION = "night_vision"

# Night Vision Params
NV_GAUSSIAN_KERNEL = (5, 5) # Noise reduction
CLAHE_CLIP_LIMIT = 4.0      # Contrast enhancement
CLAHE_TILE_GRID = (8, 8)

class CameraPipeline:
    def __init__(self):
        self.session_dir = self._create_session_dir()
        print(f"[*] Session Directory: {self.session_dir}")
        self.mp_pose = solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1, 
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_drawing = solutions.drawing_utils
        self.cap = None
        self.out = None
        self.frame_data_log = []
        
    def _create_session_dir(self):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = Path(OUTPUT_ROOT) / f"session_{timestamp}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _get_brightness(self, frame):
        """Calculates simple average brightness of the frame."""
        # Convert to HSV (V channel) or Lab (L channel) is better, 
        # but grayscale mean is robust enough for this purpose and faster.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return np.mean(gray)

    def _process_night_vision(self, frame):
        """
        B. Night-Vision Definition
        1. Grayscale
        2. Noise Reduction (Gaussian)
        3. Contrast Enhancement (CLAHE)
        4. Green Color Mapping
        """
        # 1. Grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 2. Noise Reduction
        blurred = cv2.GaussianBlur(gray, NV_GAUSSIAN_KERNEL, 0)
        
        # 3. Contrast Enhancement
        clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
        enhanced_gray = clahe.apply(blurred)
        
        # 4. Green Color Mapping (B=0, G=enhanced, R=0)
        zeros = np.zeros_like(enhanced_gray)
        green_frame = cv2.merge([zeros, enhanced_gray, zeros])
        
        # Determine input for AI (RGB format, high contrast)
        ai_frame = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB)
        
        return green_frame, ai_frame

    def run(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
        
        if not self.cap.isOpened():
            print("[ERROR] Cannot open webcam.")
            return

        # Actual Params
        real_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        real_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        real_fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(f"[*] Camera Info: {real_w}x{real_h} @ {real_fps:.1f} FPS")

        # Video Writer
        video_path = self.session_dir / "camera.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.out = cv2.VideoWriter(str(video_path), fourcc, real_fps, (real_w, real_h))

        print("[*] Starting Capture... Press 'q' to stop.")
        frame_idx = 0
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret: 
                    break
                
                # Timestamp immediately on capture
                ts_ns = time.time_ns()
                
                # A. Explicit Operating Modes
                avg_brightness = self._get_brightness(frame)
                
                # Decision Rule logic
                mode = MODE_NORMAL
                if avg_brightness < NV_THRESHOLD_LUM:
                    mode = MODE_NIGHT_VISION
                
                # Processing pipeline
                if mode == MODE_NIGHT_VISION:
                    display_frame, ai_frame = self._process_night_vision(frame)
                    overlay_color = (0, 255, 0) # Green text
                else:
                    # Normal Mode
                    display_frame = frame.copy()
                    ai_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    overlay_color = (0, 0, 255) # Red text
                
                # Pose Detection (MediaPipe)
                # Note: MediaPipe modifies image in-place if allowed, so we set flags
                ai_frame.flags.writeable = False
                results = self.mp_pose.process(ai_frame)
                
                # Extract Skeleton Data
                skeleton_data = []
                if results.pose_landmarks:
                    for i, lm in enumerate(results.pose_landmarks.landmark):
                        skeleton_data.append({
                            "id": i,
                            "x": lm.x, "y": lm.y, "z": lm.z,
                            "vis": lm.visibility
                        })

                # C. Ground-Truth Logging (Strict Schema)
                log_entry = {
                    "timestamp_ns": ts_ns,
                    "frame_id": frame_idx,
                    "lighting_mode": mode,
                    "avg_brightness": float(avg_brightness),
                    "detection": {
                        "type": "skeleton",
                        "data": skeleton_data # Empty list if no detection
                    }
                }
                self.frame_data_log.append(log_entry)
                
                # Write to video (Recording what the operator sees - the processed frame)
                # User requirement implied visual enhancement recording.
                self.out.write(display_frame)

                # D. On-Screen Feedback
                # 1. Mode
                cv2.putText(display_frame, f"MODE: {mode.upper().replace('_', ' ')}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, overlay_color, 2)
                # 2. Brightness
                cv2.putText(display_frame, f"LUM: {avg_brightness:.1f} (Thresh: {NV_THRESHOLD_LUM})", (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, overlay_color, 1)
                # 3. FPS & FrameID
                cv2.putText(display_frame, f"FPS: {real_fps:.1f} | FR: {frame_idx}", (20, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, overlay_color, 1)
                
                # 4. Skeleton Overlay
                if results.pose_landmarks:
                    self.mp_drawing.draw_landmarks(
                        display_frame, 
                        results.pose_landmarks, 
                        solutions.pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=self.mp_drawing.DrawingSpec(color=(255,255,255) if mode==MODE_NIGHT_VISION else (0,0,255), thickness=2, circle_radius=2),
                        connection_drawing_spec=self.mp_drawing.DrawingSpec(color=(255,255,255), thickness=2, circle_radius=2)
                    )

                cv2.imshow('Ground Truth Collector', display_frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                frame_idx += 1
                
        except KeyboardInterrupt:
            print("[!] Interrupted by user.")
        finally:
            self.cleanup(frame_idx, real_w, real_h, real_fps)

    def cleanup(self, total_frames, w, h, fps):
        print("\n[*] Stopping pipeline...")
        if self.cap: self.cap.release()
        if self.out: self.out.release()
        cv2.destroyAllWindows()
        
        # E. Dataset Output
        # Save Ground Truth
        json_path = self.session_dir / "ground_truth.json"
        print(f"[*] Saving {len(self.frame_data_log)} logs to {json_path}...")
        with open(json_path, 'w') as f:
            json.dump(self.frame_data_log, f, indent=None)
            
        # Save Metadata
        meta_path = self.session_dir / "metadata.json"
        metadata = {
            "os": "Windows", # Explicitly requested
            "platform": os.name,
            "resolution": [w, h],
            "fps": fps,
            "brightness_threshold": NV_THRESHOLD_LUM,
            "total_frames": total_frames,
            "start_time": self.frame_data_log[0]["timestamp_ns"] if self.frame_data_log else 0,
            "end_time": self.frame_data_log[-1]["timestamp_ns"] if self.frame_data_log else 0
        }
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=4)
        print("[SUCCESS] Pipeline Finished.")

if __name__ == "__main__":
    pipeline = CameraPipeline()
    pipeline.run()
