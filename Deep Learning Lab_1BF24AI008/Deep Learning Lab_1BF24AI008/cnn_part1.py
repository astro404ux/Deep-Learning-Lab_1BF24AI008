import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

# ==========================================
# PART 1: NumPy Convolution and Max-Pooling
# ==========================================
print("=== PART 1: NumPy Convolution and Max-Pooling == =")

def manual_convolution(image, kernel, stride=1, padding=0):
    if padding > 0:
        image = np.pad(image, padding, mode='constant', constant_values=0)
    
    i_h, i_w = image.shape
    k_h, k_w = kernel.shape
    
    out_h = (i_h - k_h) // stride + 1
    out_w = (i_w - k_w) // stride + 1
    
    output = np.zeros((out_h, out_w))
    for y in range(out_h):
        for x in range(out_w):
            region = image[y*stride:y*stride+k_h, x*stride:x*stride+k_w]
            output[y, x] = np.sum(region * kernel)
    return output

def manual_max_pooling(image, pool_size=2, stride=2):
    i_h, i_w = image.shape
    out_h = (i_h - pool_size) // stride + 1
    out_w = (i_w - pool_size) // stride + 1
    
    output = np.zeros((out_h, out_w))
    for y in range(out_h):
        for x in range(out_w):
            region = image[y*stride:y*stride+pool_size, x*stride:x*stride+pool_size]
            output[y, x] = np.max(region)
    return output

# Test with a small sample matrix
sample_matrix = np.array([
    [1, 2, 3, 0],
    [4, 5, 6, 1],
    [7, 8, 9, 2],
    [3, 2, 1, 0]
], dtype=float)

sample_kernel = np.array([
    [1, 0],
    [-1, 1]
], dtype=float)

conv_out = manual_convolution(sample_matrix, sample_kernel, stride=1, padding=0)
pool_out = manual_max_pooling(conv_out, pool_size=2, stride=2)

print("Convolution Output:\n", conv_out)
print("Max-Pooling Output:\n", pool_out)


# ==========================================
# PART 2: PyTorch CIFAR-10 CNN & Subsets
# ==========================================
print("\n=== PART 2: CIFAR-10 CNN Training & Evaluation ===")

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Transforms
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

# Load full datasets
train_val_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

# Create precise subsets as per requirements: 10,000 training, 2,000 validation, 2,000 test[span_6](start_span)[span_6](end_span)
torch.manual_seed(42)
indices = torch.randperm(len(train_val_dataset)).tolist()

train_idx = indices[:10000]
val_idx = indices[10000:12000]
test_idx = list(range(2000)) # 2,000 test subset

train_subset = Subset(train_val_dataset, train_idx)
val_subset = Subset(train_val_dataset, val_idx)
test_subset = Subset(test_dataset, test_idx)

train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_subset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_subset, batch_size=32, shuffle=False)

classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

# Define CNN Architecture
class BasicCNN(nn.Module):
    def __init__(self):
        super(BasicCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1), # Output: 32 x 32 x 32
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),               # Output: 32 x 16 x 16
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),# Output: 64 x 16 x 16
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)                # Output: 64 x 8 x 8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = BasicCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
epochs = 5
train_losses, val_losses = [], []

print("Starting Training...")
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
    
    epoch_train_loss = running_loss / len(train_loader.dataset)
    train_losses.append(epoch_train_loss)
    
    # Validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            
    epoch_val_loss = val_loss / len(val_loader.dataset)
    val_losses.append(epoch_val_loss)
    
    print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {epoch_train_loss:.4f}, Val Loss: {epoch_val_loss:.4f}")

print("Training Complete!")

# Evaluation & Confusion Matrix
model.eval()
all_preds = []
all_targets = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(labels.cpu().numpy())

# Plot Learning Curves
plt.figure(figsize=(8, 5))
plt.plot(range(1, epochs+1), train_losses, label='Training Loss')
plt.plot(range(1, epochs+1), val_losses, label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training and Validation Learning Curves')
plt.legend()
plt.savefig('learning_curves.png')
plt.close()

# Confusion Matrix Plot
cm = confusion_matrix(all_targets, all_preds)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png')
plt.close()

print("Evaluation artifacts saved successfully (learning_curves.png, confusion_matrix.png).")