import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split

# 1. Define Dataset Class
class GestureDataset(Dataset):
    def __init__(self, data_dir):
        self.X = []
        self.y = []
        self.classes = sorted(os.listdir(data_dir))
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        for cls_name in self.classes:
            cls_folder = os.path.join(data_dir, cls_name)
            if not os.path.isdir(cls_folder):
                continue
            for file_name in os.listdir(cls_folder):
                if file_name.endswith('.npy'):
                    file_path = os.path.join(cls_folder, file_name)
                    landmarks = np.load(file_path)
                    self.X.append(landmarks)
                    self.y.append(self.class_to_idx[cls_name])

        self.X = np.array(self.X, dtype=np.float32)
        self.y = np.array(self.y, dtype=np.int64)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), torch.tensor(self.y[idx])

# 2. Define Neural Network Architecture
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

# 3. Training Script Execution
if __name__ == "__main__":
    DATA_DIR = "data"
    
    # Load dataset
    dataset = GestureDataset(DATA_DIR)
    print(f"Loaded {len(dataset)} total samples across classes: {dataset.classes}")

    if len(dataset) == 0:
        print("Error: No data found! Make sure data folders exist.")
        exit()

    # Split into train (80%) and validation (20%)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    # Initialize model, loss function, and optimizer
    input_dim = 63  # 21 landmarks * (x, y, z)
    num_classes = len(dataset.classes)
    model = GestureClassifier(input_dim, num_classes)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training Loop
    epochs = 25
    print("\nStarting training...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # Validation accuracy check
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_acc = 100 * correct / total if total > 0 else 0
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.4f}, Val Accuracy: {val_acc:.2f}%")

    # Save trained model weights and class labels
    os.makedirs("models", exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'classes': dataset.classes
    }, "models/gesture_model.pth")
    
    print("\nTraining complete! Model saved to models/gesture_model.pth")