import cv2
import mediapipe as mp
import numpy as np
import os

print("--- Yany Sequence Data Collector ---")
GESTURE_NAME = input("Enter dynamic gesture name (e.g., swipe_left, wave, push): ").strip().lower()

if not GESTURE_NAME:
    print("Error: Gesture name cannot be empty!")
    exit()

DATA_DIR = os.path.join("data_sequences", GESTURE_NAME)
os.makedirs(DATA_DIR, exist_ok=True)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
sequence_count = 0
max_sequences = 100  # Number of sequences to record
sequence_length = 30  # Number of frames per sequence

print(f"\nRecording sequences for: '{GESTURE_NAME}'")
print("Press 's' to start recording a sequence. Press 'q' to quit.")

recording = False
current_sequence = []

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    # Draw landmarks if hand is present
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            if recording:
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])
                current_sequence.append(landmarks)

    # Check if sequence is complete
    if recording and len(current_sequence) == sequence_length:
        np.save(os.path.join(DATA_DIR, f"{sequence_count}.npy"), np.array(current_sequence))
        sequence_count += 1
        recording = False
        current_sequence = []
        print(f"Saved sequence {sequence_count}/{max_sequences}")

    # UI Status Text
    status_color = (0, 0, 255) if recording else (0, 255, 0)
    status_msg = f"Recording... ({len(current_sequence)}/{sequence_length})" if recording else "Ready (Press 's' to record)"
    
    cv2.putText(frame, f"Gesture: {GESTURE_NAME} | Saved: {sequence_count}/{max_sequences}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(frame, status_msg, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

    cv2.imshow("Yany - Sequence Collector", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s') and not recording:
        recording = True
        current_sequence = []
    elif key == ord('q') or sequence_count >= max_sequences:
        break

cap.release()
cv2.destroyAllWindows()
print(f"\nSuccessfully collected {sequence_count} sequences for '{GESTURE_NAME}' in data_sequences/{GESTURE_NAME}/!")