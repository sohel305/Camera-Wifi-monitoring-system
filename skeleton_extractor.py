import cv2
import mediapipe as mp
import time
import sys
import numpy as np
import json
import os
import platform
from datetime import datetime
import urllib.request

# New Imports for Tasks API
import mediapipe.tasks as mpt
from mediapipe.tasks.python import vision

# --- Configuration ---
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
TARGET_FPS = 30.0

# Night Vision Constants
NV_THRESHOLD = 60.0  # Brightness threshold to switch modes
CLAHE_CLIP = 4.0     # Contrast limit for CLAHE

# Camera Config
# MODEL_PATH defines the model loaded by tasks API
MODEL_PATH = 'pose_landmarker_full.task' # Switched to FULL model for better multi-pose accuracy

def download_model():
    """Downloads the MediaPipe Pose Landmarker model if not present."""
    if not os.path.exists(MODEL_PATH):
        # Full model URL
        url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
        print(f"[*] Downloading model from {url}...")
        try:
            urllib.request.urlretrieve(url, MODEL_PATH)
            print("[*] Model downloaded successfully.")
        except Exception as e:
            print(f"[!] Failed to download model: {e}")
            exit(1)

class PersonTrack:
    def __init__(self, track_id):
        self.track_id = track_id
        self.prev_timestamp_ns = None
        self.prev_center = None # (x, y)
        self.state = {
            "x": 0.0, "y": 0.0,
            "vx": 0.0, "vy": 0.0,
            "speed": 0.0,
            "confidence": 0.0,
            "status": "TRACK_LOST" # Start as LOST until first update
        }
        self.last_pose_landmarks = None # Normalized landmarks list [[x,y,v], ...]
        
        # Smoothing
        self.smoothed_vx = 0.0
        self.smoothed_vy = 0.0
        self.ALPHA = 0.4 
        
        # State Machine
        self.consecutive_visible = 0

    def update(self, timestamp_ns, landmarks):
        """Update track with a matched detection. landmarks is a list of landmark objects."""
        # Extract hips (Left=23, Right=24)
        # Note: In Tasks API landmarks are objects with x, y, z, visibility, presence
        if len(landmarks) < 25:
             return self.predict(timestamp_ns)

        left_hip = landmarks[23]
        right_hip = landmarks[24]
        cx = (left_hip.x + right_hip.x) / 2
        cy = (left_hip.y + right_hip.y) / 2
        
        raw_vx, raw_vy = 0.0, 0.0
        
        if self.prev_timestamp_ns is not None:
            dt_sec = (timestamp_ns - self.prev_timestamp_ns) / 1e9
            if 0 < dt_sec < 1.0: 
                raw_vx = (cx - self.prev_center[0]) / dt_sec
                raw_vy = (cy - self.prev_center[1]) / dt_sec
        
        # EMA Smoothing
        self.smoothed_vx = self.ALPHA * raw_vx + (1 - self.ALPHA) * self.smoothed_vx
        self.smoothed_vy = self.ALPHA * raw_vy + (1 - self.ALPHA) * self.smoothed_vy
        speed = (self.smoothed_vx**2 + self.smoothed_vy**2)**0.5

        # Update internals
        self.prev_timestamp_ns = timestamp_ns
        self.prev_center = (cx, cy)
        self.last_pose_landmarks = [[lm.x, lm.y, lm.visibility] for lm in landmarks]
        
        # --- STATE MACHINE (VISIBLE) ---
        self.state["confidence"] = min(1.0, self.state["confidence"] + 0.1)
        self.consecutive_visible += 1
        
        status = self.state["status"]
        if self.state["confidence"] > 0.5 and self.consecutive_visible > 3:
            status = "TRACK_VISIBLE"
        elif status == "TRACK_PREDICTED" and self.state["confidence"] > 0.5:
             status = "TRACK_VISIBLE"
        
        self.state.update({
            "x": cx, "y": cy,
            "vx": self.smoothed_vx, "vy": self.smoothed_vy,
            "raw_vx": raw_vx, "raw_vy": raw_vy,
            "speed": speed,
            "confidence": self.state["confidence"],
            "status": status
        })
        return self.state

    def predict(self, timestamp_ns):
        """Predict track state when no matching detection is found."""
        if self.prev_timestamp_ns == None:
            return self.state
            
        dt_sec = (timestamp_ns - self.prev_timestamp_ns) / 1e9
        
        if dt_sec > 1.0:
            self.state["status"] = "TRACK_LOST"
            self.state["confidence"] = 0.0
            return self.state
        
        self.consecutive_visible = 0
        self.smoothed_vx *= 0.98
        self.smoothed_vy *= 0.98
            
        new_x = self.state["x"] + self.smoothed_vx * dt_sec
        new_y = self.state["y"] + self.smoothed_vy * dt_sec
        new_speed = (self.smoothed_vx**2 + self.smoothed_vy**2)**0.5
        
        # --- STATE MACHINE (OCCLUDED) ---
        new_conf = self.state["confidence"] * 0.95
        status = "TRACK_LOST"
        if new_conf > 0.3:
            status = "TRACK_PREDICTED"
        
        self.prev_timestamp_ns = timestamp_ns
        self.prev_center = (new_x, new_y)
        
        self.state.update({
            "x": new_x, "y": new_y,
            "vx": self.smoothed_vx, "vy": self.smoothed_vy,
            "speed": new_speed,
            "confidence": new_conf,
            "status": status
        })
        
        # Shift Ghost Landmarks
        if self.last_pose_landmarks:
            dx = self.smoothed_vx * dt_sec
            dy = self.smoothed_vy * dt_sec
            shifted = []
            for lm in self.last_pose_landmarks:
                shifted.append([lm[0] + dx, lm[1] + dy, lm[2]])
            self.last_pose_landmarks = shifted
            
        return self.state

class TrackManager:
    def __init__(self):
        self.tracks = {} # id -> PersonTrack
        self.next_id = 1
        self.MAX_MATCH_DIST = 0.3 # Increased margin for easier matching
    
    def process_detections(self, timestamp_ns, detection_landmarks_list):
        """
        Associates detections to tracks, creates new tracks, handles predictions.
        detection_landmarks_list: List of landmark lists.
        """
        # 1. Predict all existing tracks (no-op logic wise, just conceptual)
        # We "pre-predict" location to match against new detection
        # Note: The track's state is not continuously updated until we confirm match or miss
        # But simpler here: use current (last known) state for matching
        pass

        # 2. Association (Greedy)
        unmatched_detections = []
        matched_track_ids = set()
        
        # Simple Greedy Matching
        # We should calculate all pairs first, but loop-greedy is okay for small N
        for landmarks in detection_landmarks_list:
            if len(landmarks) < 25: continue
            
            # center
            cx = (landmarks[23].x + landmarks[24].x) / 2
            cy = (landmarks[23].y + landmarks[24].y) / 2
            
            best_id = None
            min_dist = self.MAX_MATCH_DIST
            
            for tid, track in self.tracks.items():
                if tid in matched_track_ids: continue
                
                # Compare dist to track's last known position
                dist = ((track.state["x"] - cx)**2 + (track.state["y"] - cy)**2)**0.5
                if dist < min_dist:
                    min_dist = dist
                    best_id = tid
            
            if best_id is not None:
                matched_track_ids.add(best_id)
                self.tracks[best_id].update(timestamp_ns, landmarks)
            else:
                unmatched_detections.append(landmarks)
        
        # 3. Handle Unmatched Tracks (Prediction/Lost)
        track_ids_to_remove = []
        for tid, track in self.tracks.items():
            if tid not in matched_track_ids:
                track.predict(timestamp_ns)
                if track.state["status"] == "TRACK_LOST" and track.state["confidence"] == 0:
                    track_ids_to_remove.append(tid)
                    
        for tid in track_ids_to_remove:
            print(f"[*] Track ID {tid} deleted (Lost).")
            del self.tracks[tid]
            
        # 4. Create New Tracks
        for landmarks in unmatched_detections:
            new_track = PersonTrack(self.next_id)
            print(f"[*] New Track ID {new_track.track_id} created.")
            new_track.update(timestamp_ns, landmarks)
            self.tracks[self.next_id] = new_track
            self.next_id += 1

def get_brightness(frame):
    """Calculates average brightness of the frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return np.mean(gray)

def process_night_vision(frame):
    """Applies night vision effect: CLAHE + Green Tint."""
    # 1. Convert to Grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 2. Apply CLAHE (Contrast Enhancement)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(8, 8))
    enhanced_gray = clahe.apply(gray)
    
    # 3. Create Green Vision Effect (B=0, G=Enhanced, R=0)
    zeros = np.zeros_like(enhanced_gray)
    green_frame = cv2.merge([zeros, enhanced_gray, zeros])
    
    # 4. Prepare for AI (RGB format but using the enhanced gray lines)
    # MediaPipe works best with high contrast, so we use the enhanced gray converted to RGB
    ai_frame = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB)
    
    return green_frame, ai_frame

def draw_ghost_skeleton(image, landmarks, connections, color):
    """Draws a ghost skeleton."""
    h, w, _ = image.shape
    for lm in landmarks:
        px, py = int(lm[0] * w), int(lm[1] * h)
        cv2.circle(image, (px, py), 2, color, -1)
    
    for start_idx, end_idx in connections:
        if start_idx < len(landmarks) and end_idx < len(landmarks):
            pt1 = landmarks[start_idx]
            pt2 = landmarks[end_idx]
            p1 = (int(pt1[0] * w), int(pt1[1] * h))
            p2 = (int(pt2[0] * w), int(pt2[1] * h))
            cv2.line(image, p1, p2, color, 1)

def get_track_color(track_id):
    # Simple color cycle logic
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255), (255, 0, 255)]
    return colors[track_id % len(colors)]

def main():
    # 0. Download Model
    download_model()

    # 1. Initialize MediaPipe Pose Landmarker (Tasks API)
    base_options = mpt.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=5, # Multi-Pose Support
        min_pose_detection_confidence=0.3, # Lower threshold
        min_pose_presence_confidence=0.3,
        min_tracking_confidence=0.3
    )
    detector = vision.PoseLandmarker.create_from_options(options)
    
    # Utils for drawing (we need to adapt standard mpl drawing to tasks result manually or convert)
    # The Tasks API result format is different, standard mp_drawing.draw_landmarks might expect normalized landmark list protobuf
    # We will draw manually or convert.
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    # Helper to convert Tasks API landmark object to Protobuf for mp_drawing
    from mediapipe.framework.formats import landmark_pb2

    def to_pb_landmarks(landmarks):
        return landmark_pb2.NormalizedLandmarkList(
            landmark=[
                landmark_pb2.NormalizedLandmark(x=lm.x, y=lm.y, z=lm.z, visibility=lm.visibility)
                for lm in landmarks
            ]
        )

    # 2. Initialize Camera
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open webcam at index {CAMERA_INDEX}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    # Allow camera to warm up
    time.sleep(1.0) 
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[*] Camera initialized: {actual_width}x{actual_height} @ {actual_fps} FPS")

    # 3. Session Setup
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = os.path.join("dataset", f"session_{timestamp_str}")
    os.makedirs(session_dir, exist_ok=True)
    print(f"[*] Session Directory: {session_dir}")

    # Video Writer
    video_path = os.path.join(session_dir, "camera.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Platform independent-ish
    out_video = cv2.VideoWriter(video_path, fourcc, actual_fps, (actual_width, actual_height))
    
    # Data Log list
    frame_logs = []
    
    # Initialize Tracker Manager
    track_manager = TrackManager()

    print("[*] Starting extraction. Press 'q' to stop.")
    
    frame_count = 0
    start_time_ns = time.time_ns()
    
    try:
        while True:
            # 4. Capture Frame
            ret, frame = cap.read()
            if not ret:
                print("[!] Failed to grab frame.")
                break

            timestamp_ns = time.time_ns()
            timestamp_ms = int((timestamp_ns - start_time_ns) / 1e6) # Relative ms for Tasks API

            # --- NIGHT VISION LOGIC ---
            avg_brightness = get_brightness(frame)
            mode = "normal" 
            
            if avg_brightness < NV_THRESHOLD:
                mode = "night_vision"
                display_frame, ai_input_frame = process_night_vision(frame)
            else:
                mode = "normal"
                display_frame = frame
                ai_input_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # 5. Process Frame with Tasks API
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=ai_input_frame)
            detection_result = detector.detect_for_video(mp_image, timestamp_ms)

            # 6. Multi-Tracking Processing
            # detection_result.pose_landmarks is a list of lists of NormalizedLandmark
            detection_list = detection_result.pose_landmarks if detection_result.pose_landmarks else []
            
            if frame_count % 30 == 0:
                print(f"DEBUG: Frame {frame_count} - Detected {len(detection_list)} poses")
            
            track_manager.process_detections(timestamp_ns, detection_list)
            
            # 7. Visualization Loop
            keypoints_log_data = {}
            track_states_log = {}
            
            landmark_style = mp_drawing.DrawingSpec(color=(255, 255, 255) if mode == "night_vision" else (0, 0, 255), thickness=2, circle_radius=2)
            connection_style = mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2)
            
            # --- Draw Detection (Source) ---
            # We iterate over the detection list to draw all skeletons
            for i, landmarks in enumerate(detection_list):
                 # Convert to proto for drawing utils
                 proto_landmarks = to_pb_landmarks(landmarks)
                 mp_drawing.draw_landmarks(
                    display_frame, proto_landmarks, mp.solutions.pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=landmark_style, connection_drawing_spec=connection_style
                )
                 
                 # Log only the first/all?? Let's log all with index suffix if mulitple?
                 # Or structure JSON as list of skeletons. 
                 # For backward compat, we might break schema if we change to list.
                 # Task requirement said: "keypoints: {name: ...}" which implies one person.
                 # But we are doing multi-person now. Let's make keypoints a dictionary of dictionaries keyed by Track ID later?
                 # Or just log the raw detection as "skeleton_0", "skeleton_1" etc.
                 for idx, landmark in enumerate(landmarks):
                    landmark_name = mp.solutions.pose.PoseLandmark(idx).name
                    keypoints_log_data[f"p{i}_{landmark_name}"] = [landmark.x, landmark.y, landmark.visibility]

            # --- Draw Tracks ---
            for tid, track in track_manager.tracks.items():
                state = track.state
                status = state["status"]
                conf = state["confidence"]
                
                track_states_log[tid] = state
                
                if status == "TRACK_LOST": continue
                
                track_color = get_track_color(tid)
                
                # Draw Ghost Skeleton if Predicted
                if status == "TRACK_PREDICTED":
                   draw_ghost_skeleton(display_frame, track.last_pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS, track_color)
                
                # Draw Track Info
                cx, cy = state["x"], state["y"]
                px, py = int(cx * actual_width), int(cy * actual_height)
                
                # ID Label
                cv2.putText(display_frame, f"ID: {tid}", (px, py - 20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, track_color, 2)
                            
                # Velocity & Center
                cv2.circle(display_frame, (px, py), 5, track_color, -1)
                
                scale = 0.2 * actual_width
                vx, vy = state["vx"], state["vy"]
                end_x = int(px + vx * scale)
                end_y = int(py + vy * scale)
                cv2.arrowedLine(display_frame, (px, py), (end_x, end_y), track_color, 2, tipLength=0.3)
                
                # Confidence
                if status == "TRACK_PREDICTED":
                    cv2.putText(display_frame, f"Conf: {conf:.2f} (PRED)", (px, py + 20), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, track_color, 1)

            # 8. Log Data
            log_entry = {
                "frame_id": frame_count,
                "timestamp_ns": timestamp_ns,
                "lighting_mode": mode,
                "keypoints": keypoints_log_data,
                "tracks": track_states_log
            }
            frame_logs.append(log_entry)
            out_video.write(display_frame)

            cv2.imshow('Skeleton Extractor', display_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            frame_count += 1
    
    except KeyboardInterrupt:
        print("[!] Interrupted.")
    finally:
        print("[*] Saving data logs...")
        
        # Save JSON
        json_path = os.path.join(session_dir, "skeleton.json")
        try:
            with open(json_path, 'w') as f:
                json.dump(frame_logs, f, indent=2)
            print(f"[SUCCESS] Data saved to {session_dir}")
        except Exception as e:
            print(f"[ERROR] Failed to save JSON: {e}")
            
        # Metadata
        meta_path = os.path.join(session_dir, "metadata.json")
        metadata = {
            "os": platform.system(),
            "resolution": [actual_width, actual_height],
            "fps": actual_fps,
            "nv_threshold": NV_THRESHOLD,
            "detection_type": "skeleton",
            "session_start": start_time_ns
        }
        try:
             with open(meta_path, 'w') as f:
                json.dump(metadata, f, indent=2)
        except Exception as e: pass

        cap.release()
        out_video.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
