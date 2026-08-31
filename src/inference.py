import cv2
import mediapipe as mp
import numpy as np
import os
import time
import torch
import torch.nn as nn
import pyautogui

# Disable PyAutoGUI fail-safe for smooth execution (optional)
pyautogui.FAILSAFE = False

# 1. Re-define the Model Architecture
class GestureClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(GestureClassifier, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# 2. Load Model and Classes
MODEL_PATH = "models/gesture_model.pth"
if not os.path.exists(MODEL_PATH):
    print("Error: Model file not found! Train the model first.")
    exit()

checkpoint = torch.load(MODEL_PATH)
classes = checkpoint['classes']
input_dim = 63  # 21 landmarks * (x, y, z)
num_classes = len(classes)

model = GestureClassifier(input_dim, num_classes)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"Loaded model successfully! Recognizing classes: {classes}")

# 3. Initialize MediaPipe and Webcam
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
print("Starting Yany Interactive Control... Press 'q' to exit.")

# Setup resizable window to fill the screen nicely
window_name = "Yany - Interactive Gesture Control"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 1280, 720)

# Variables for cooldown control to prevent spamming keys
last_action_time = 0
cooldown = 1.5  # Seconds between actions

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    prediction_text = "No Hand Detected"
    confidence_text = ""
    action_status = ""

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Extract landmarks
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            
            # Prepare tensor for model
            input_tensor = torch.tensor([landmarks], dtype=torch.float32)
            
            # Predict
            with torch.no_grad():
                outputs = model(input_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                confidence, predicted_idx = torch.max(probabilities, dim=1)
                
                predicted_class = classes[predicted_idx.item()]
                conf_score = confidence.item() * 100

                prediction_text = f"Gesture: {predicted_class}"
                confidence_text = f"Confidence: {conf_score:.1f}%"

                # Trigger PC actions with confidence threshold and cooldown
                current_time = time.time()
                if conf_score > 85.0 and (current_time - last_action_time) > cooldown:
                    if predicted_class == "thumbs_up":
                        pyautogui.press('playpause')
                        action_status = "Action: Play/Pause"
                        last_action_time = current_time
                        
                    elif predicted_class == "open_palm":
                        pyautogui.press('space')
                        action_status = "Action: Spacebar Triggered"
                        last_action_time = current_time
                        
                    elif predicted_class == "fist":
                        pyautogui.hotkey('ctrl', 'down')
                        action_status = "Action: Volume Down"
                        last_action_time = current_time
                        
                    elif predicted_class == "peace_sign":
                        pyautogui.hotkey('ctrl', 'up')
                        action_status = "Action: Volume Up"
                        last_action_time = current_time

    # Display UI text on the frame
    cv2.putText(frame, prediction_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, confidence_text, (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
    if action_status:
        cv2.putText(frame, action_status, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

    cv2.imshow(window_name, frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()