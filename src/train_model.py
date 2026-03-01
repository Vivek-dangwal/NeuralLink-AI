import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# --- 1. SMART PATH LOGIC ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'data'))
MODEL_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'models'))

# --- 2. LOAD THE DATA ---
actions = np.array(['hello', 'thanks', 'iloveyou'])
label_map = {label:num for num, label in enumerate(actions)}

sequences, labels = [], []
print("Loading data from folders...")

for action in actions:
    for sequence_num in range(30): # 30 videos per sign
        window = []
        for frame_num in range(30): # 30 frames per video
            file_path = os.path.join(DATA_PATH, action, str(sequence_num), f"{frame_num}.npy")
            if os.path.exists(file_path):
                res = np.load(file_path)
                window.append(res)
            else:
                # Fill with zeros if a frame is missing
                window.append(np.zeros(63))
        sequences.append(window)
        labels.append(label_map[action])

X = np.array(sequences)
y = to_categorical(labels).astype(int)

# Split into Training (95%) and Testing (5%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05)

# --- 3. BUILD THE LSTM BRAIN ---
# This architecture is perfect for sequential hand movements
model = Sequential()
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 63)))
model.add(LSTM(128, return_sequences=False, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax')) 

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

# --- 4. START TRAINING ---
print("\nTraining Neural-Link Brain... this will take about 2-3 minutes.")
model.fit(X_train, y_train, epochs=200)

# --- 5. SECURE SAVE ---
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

model_save_path = os.path.join(MODEL_DIR, 'neural_link.h5')
model.save(model_save_path)

print("\n" + "="*40)
print(f"SUCCESS! Brain saved at: {model_save_path}")
print("="*40)