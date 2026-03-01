import cv2
import numpy as np
import os
import time
import mediapipe as mp
from tensorflow.keras.models import load_model
import pyttsx3 
import threading

# --- 1. SETUP & PATHS ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'neural_link.h5')
HAND_MODEL = os.path.join(BASE_DIR, 'models', 'hand_landmarker.task')

# Load AI Brain
actions = np.array(['hello', 'thanks', 'iloveyou'])
model = load_model(MODEL_PATH)

# --- 2. VIDEO RECORDER ---
fourcc = cv2.VideoWriter_fourcc(*'XVID')
# Saving as avi for best compatibility with OpenCV on Windows
out = cv2.VideoWriter(os.path.join(BASE_DIR, 'NeuralLink_Branded_Demo.avi'), fourcc, 20.0, (640, 480))

# --- 3. THREADED VOICE ENGINE ---
def speak(text):
    def internal_speak():
        try:
            temp_engine = pyttsx3.init()
            temp_engine.setProperty('rate', 150)
            temp_engine.say(text)
            temp_engine.runAndWait()
            temp_engine.stop()
        except: pass 
    threading.Thread(target=internal_speak, daemon=True).start()

# --- 4. MEDIAPIPE SETUP ---
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=HAND_MODEL),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1)

sequence = []
sentence = []
last_spoken = ""
threshold = 0.92 

# --- 5. THE LOOP ---
with HandLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture(0)
    
    # Set window to Full Screen
    window_name = 'NeuralLink-AI: Real-Time Translator'
    cv2.namedWindow(window_name, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    print("RECORDING BRANDED DEMO... Press ESC to finish.")

    while cap.isOpened():
        success, frame = cap.read()
        if not success: break
        frame = cv2.flip(frame, 1)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = landmarker.detect_for_video(mp_image, int(time.time() * 1000))

        current_conf = 0
        predicted_action = "Waiting..."

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            keypoints = np.array([[lm.x, lm.y, lm.z] for lm in landmarks]).flatten()
            sequence.append(keypoints)
            sequence = sequence[-30:]
            
            for lm in landmarks:
                x, y = int(lm.x * frame.shape[1]), int(lm.y * frame.shape[0])
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
        else:
            sequence = []
            last_spoken = ""

        if len(sequence) == 30:
            res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
            predicted_action = actions[np.argmax(res)]
            current_conf = res[np.argmax(res)]

            if current_conf > threshold and predicted_action != last_spoken:
                sentence.append(predicted_action)
                if len(sentence) > 5: sentence = sentence[-5:]
                speak(predicted_action)
                last_spoken = predicted_action
                sequence = [] 

        # --- UI OVERLAY ---
        # Top bar for real-time translation
        cv2.rectangle(frame, (0,0), (640, 60), (30, 30, 30), -1)
        cv2.putText(frame, " | ".join(sentence).upper(), (10, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        
        # --- DEVELOPER BRANDING (Bottom-Right) ---
        # Subtle dark box for the name
        cv2.rectangle(frame, (400, 420), (640, 480), (45, 45, 45), -1)
        cv2.putText(frame, "NeuralLink-AI", (415, 445), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, "Dev: Vivek Dangwal", (415, 470), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        
        # Confidence Score (Bottom-Left)
        cv2.putText(frame, f"AI: {int(current_conf*100)}%", (10, 470), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

        # Write to video file
        out.write(frame)

        cv2.imshow(window_name, frame)
        if cv2.waitKey(1) & 0xFF == 27: break

cap.release()
out.release()
cv2.destroyAllWindows()