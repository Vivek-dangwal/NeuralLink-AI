import cv2
import mediapipe as mp
import numpy as np
import time
import os

# 1. SETUP THE MODERN TASK ENGINE
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Path to your model file
model_path = os.path.join('models', 'hand_landmarker.task')

# 2. CREATE THE TRACKER
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1)

print("Starting Camera... Press 'ESC' to stop.")

with HandLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        success, frame = cap.read()
        if not success: break

        frame = cv2.flip(frame, 1)
        # Convert to MediaPipe Image format
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        # Get timestamp in milliseconds
        frame_timestamp_ms = int(time.time() * 1000)

        # 3. DETECT HANDS
        result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

        # 4. DRAW DOTS MANUALLY (More control for you!)
        if result.hand_landmarks:
            for landmarks in result.hand_landmarks:
                for landmark in landmarks:
                    x = int(landmark.x * frame.shape[1])
                    y = int(landmark.y * frame.shape[0])
                    cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

        cv2.imshow("NeuralLink-AI: Hand Tracking", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()