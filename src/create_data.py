import cv2
import mediapipe as mp
import numpy as np
import os
import time

# --- 1. SMART PATH LOGIC ---
# Find exactly where this script is on your computer
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Set the Data and Model paths relative to the script
DATA_PATH = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'data'))
MODEL_PATH = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'models', 'hand_landmarker.task'))

actions = np.array(['hello', 'thanks', 'iloveyou'])
no_sequences = 30 
sequence_length = 30 

# Create folders for data
for action in actions: 
    for sequence in range(no_sequences):
        path = os.path.join(DATA_PATH, action, str(sequence))
        if not os.path.exists(path):
            os.makedirs(path)

# --- 2. TRACKER SETUP ---
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Check if model exists
if not os.path.exists(MODEL_PATH):
    print(f"ERROR: Model not found at {MODEL_PATH}")
    exit()

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1)

# --- 3. RECORDING LOGIC ---
with HandLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture(0)
    print("Starting Collection. Press 'ESC' to quit.")
    
    for action in actions:
        for sequence in range(no_sequences):
            for frame_num in range(sequence_length):

                success, frame = cap.read()
                if not success: break
                frame = cv2.flip(frame, 1)
                
                # AI Detection
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = landmarker.detect_for_video(mp_image, int(time.time() * 1000))

                # Visual Feedback
                if frame_num == 0: 
                    cv2.putText(frame, 'STARTING COLLECTION', (120,200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255, 0), 4, cv2.LINE_AA)
                    cv2.putText(frame, f'Sign: {action} | Video: {sequence}', (15,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
                    cv2.imshow('OpenCV Feed', frame)
                    cv2.waitKey(1500) # Short break to reset your hand
                else: 
                    cv2.putText(frame, f'Recording {action} #{sequence}', (15,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.imshow('OpenCV Feed', frame)

                # Export Landmarks
                keypoints = np.zeros(21 * 3) # 21 points * (x,y,z)
                if result.hand_landmarks:
                    # Flattening landmarks into a 1D array of 63 numbers
                    keypoints = np.array([[lm.x, lm.y, lm.z] for lm in result.hand_landmarks[0]]).flatten()
                
                npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num))
                np.save(npy_path, keypoints)

                if cv2.waitKey(1) & 0xFF == 27:
                    cap.release()
                    cv2.destroyAllWindows()
                    exit()
                    
    cap.release()
    cv2.destroyAllWindows()
    print("DATA COLLECTION COMPLETE!")