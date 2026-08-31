# Yany: Real-Time Gesture-Based Computer Control System

Yany is an end-to-end computer vision and deep learning application that allows users to control their PC media and system actions using custom hand gestures captured via a standard webcam.

## Tech Stack
- **Python**
- **MediaPipe**: For high-performance hand landmark extraction (21 3D coordinates).
- **PyTorch**: Custom multi-class neural network classifier for gesture recognition.
- **OpenCV**: Real-time video frame processing, full-screen UI rendering, and visualization.
- **PyAutoGUI**: System-level automation and shortcut triggering.
- **Scikit-Learn, Seaborn & Matplotlib**: Rigorous model evaluation and confusion matrix generation.

## Project Structure
```text
Yany/
│
├── data/                 # Saved .npy landmark datasets per gesture (fist, open_palm, thumbs_up)
├── models/               # Saved PyTorch checkpoints (.pth) and evaluation plots (.png)
├── src/                  # Source code scripts
│   ├── collect_data.py   # Interactive multi-gesture data collector
│   ├── train_model.py    # PyTorch neural network training script
│   ├── evaluate.py       # Performance evaluation and confusion matrix generator
│   └── inference.py      # Real-time live inference and PC action control
├── requirements.txt      # Project dependencies
└── README.md