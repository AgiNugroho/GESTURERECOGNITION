import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import numpy as np
import pygame
import tf_keras as keras
import time
import sys

THRESHOLD = 0.94
COOLDOWN_TIME = 2.0
CAMERA_INDEX = 0

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

pygame.mixer.pre_init(44100, -16, 2, 512)
pygame.mixer.init()
audio_channel = pygame.mixer.Channel(0)

# 1. FIXED: Mapping your AI classes to your WAV files
# Map the 'letter' from your class_names to the sound key
label_to_sound = {
    "a": "selamat",
    "b": "berjuang",
    "c": "sukses",
    "d": "hedup"
}

gesture_sounds = {}
sound_files = {
    "selamat": "selamat.wav",
    "berjuang": "berjuang.wav",
    "sukses": "sukses.wav",
    "hedup": "hedup.wav"
}

for key, filename in sound_files.items():
    path = os.path.join(BASE_DIR, filename)
    if os.path.exists(path):
        gesture_sounds[key] = pygame.mixer.Sound(path)
    else:
        print(f"⚠️ Warning: {filename} not found.")

try:
    model_path = os.path.join(BASE_DIR, "keras_model.h5")
    model = keras.models.load_model(model_path, compile=False)
    # Ensure these match your labels.txt exactly
    class_names = ["0 a", "1 b", "2 c", "3 d", "4 empty"]
    print("✅ Engine Loaded.")
except Exception as e:
    print(f"❌ Startup Error: {e}")
    sys.exit()

cap = cv2.VideoCapture(CAMERA_INDEX)
last_played = None
last_trigger_time = 0
is_running = False

def draw_styled_ui(img, label, confidence, is_active, is_playing):
    h, w, _ = img.shape
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)
    
    color = (0, 255, 127) if is_active else (200, 200, 200)
    if is_playing: color = (0, 165, 255)

    cv2.putText(img, f"CLASS: {label.upper()}", (20, 35), cv2.FONT_HERSHEY_TRIPLEX, 0.7, (255, 255, 255), 1)
    
    status = "AUDIO PLAYING..." if is_playing else "SYSTEM ACTIVE"
    cv2.putText(img, status, (w - 220, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

while True:
    ret, frame = cap.read()
    if not ret: continue
    frame = cv2.flip(frame, 1)

    if not is_running:
        cv2.putText(frame, "READY - PRESS [ S ]", (180, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    else:
        img_input = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
        img_input = np.asarray(img_input, dtype=np.float32).reshape(1, 224, 224, 3)
        img_input = (img_input / 127.5) - 1
        
        prediction = model.predict(img_input, verbose=0)
        index = np.argmax(prediction)
        confidence = prediction[0][index]
        
        # Extracts 'a', 'b', 'c', etc.
        raw_label = class_names[index].split(" ", 1)[1]

        current_time = time.time()
        is_recognized = confidence > THRESHOLD and raw_label != "empty"
        is_busy = audio_channel.get_busy()

        if is_recognized and not is_busy:
            # 2. FIXED: Link the raw label to the sound key
            sound_key = label_to_sound.get(raw_label)
            
            if sound_key and (sound_key != last_played or (current_time - last_trigger_time > COOLDOWN_TIME)):
                if sound_key in gesture_sounds:
                    audio_channel.play(gesture_sounds[sound_key])
                    print(f"🔊 Playing Sound for Class {raw_label}: {sound_key}.wav")
                    last_trigger_time = current_time
                    last_played = sound_key
        
        if raw_label == "empty":
            last_played = None

        draw_styled_ui(frame, raw_label, confidence, is_recognized, is_busy)

    cv2.imshow("hidupjo-", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'): is_running = True
    if key == ord('q'): break

cap.release()
cv2.destroyAllWindows()
pygame.quit()