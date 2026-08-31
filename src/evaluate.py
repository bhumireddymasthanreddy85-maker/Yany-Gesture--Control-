import os
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Re-define the Model Architecture (matches train_model.py and inference.py)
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

def evaluate_model():
    MODEL_PATH = "models/gesture_model.pth"
    if not os.path.exists(MODEL_PATH):
        print("Error: Model file not found! Train the model first.")
        return

    checkpoint = torch.load(MODEL_PATH)
    classes = checkpoint['classes']
    input_dim = 63
    num_classes = len(classes)

    model = GestureClassifier(input_dim, num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Load dataset for evaluation
    X, y = [], []
    DATA_DIR = "data"
    
    for label_idx, class_name in enumerate(classes):
        class_dir = os.path.join(DATA_DIR, class_name)
        if not os.path.exists(class_dir):
            continue
        for file_name in os.listdir(class_dir):
            if file_name.endswith('.npy'):
                file_path = os.path.join(class_dir, file_name)
                landmarks = np.load(file_path)
                X.append(landmarks)
                y.append(label_idx)

    if len(X) == 0:
        print("Error: No data found for evaluation!")
        return

    X = torch.tensor(np.array(X), dtype=torch.float32)
    y = torch.tensor(np.array(y), dtype=torch.long)

    # Run Inference
    with torch.no_grad():
        outputs = model(X)
        _, preds = torch.max(outputs, 1)

    y_true = y.numpy()
    y_pred = preds.numpy()

    # Print Metrics
    print("\n--- Classification Report ---")
    print(classification_report(y_true, y_pred, target_names=classes))

    # Generate Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Yany - Gesture Confusion Matrix')
    
    # Save plot
    os.makedirs("models", exist_ok=True)
    plot_path = "models/confusion_matrix.png"
    plt.savefig(plot_path)
    print(f"\nConfusion matrix saved successfully to '{plot_path}'!")
    plt.show()

if __name__ == "__main__":
    evaluate_model()