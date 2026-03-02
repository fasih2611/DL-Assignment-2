from torch.optim import Adam
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as T
from PIL import Image

DATA_DIR = './processed_data'
TRAIN_FILE = os.path.join(DATA_DIR, 'quickdraw_train.npz')
TEST_FILE = os.path.join(DATA_DIR, 'quickdraw_test.npz')

BATCH_SIZE = 1024
EPOCHS = 40
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {DEVICE}")


class QuickDrawDataset(Dataset):
    def __init__(self, file_path, mode='train', transform=None, use_hog=True):
        self.mode = mode
        self.transform = transform
        self.use_hog = use_hog

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Could not find file: {file_path}")

        data = np.load(file_path)
        if mode == 'train':
            self.x = data['x_train']
            self.y = data['y_train']
        elif mode == 'test':
            self.x = data['test_images']
            self.y = None
        self.x = self.x.astype(np.uint8)

        if self.y is not None:
            self.classes = np.unique(self.y)
        else:
            self.classes = np.ndarray(15)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        img_np = self.x[idx].reshape(28, 28)
        img_pil = Image.fromarray(img_np, mode='L')

        if self.transform:
            img_pil = self.transform(img_pil)

        if isinstance(img_pil, torch.Tensor):
            aug_img_np = img_pil.squeeze().cpu().numpy()
        else:
            aug_img_np = np.array(img_pil)

        if self.y is not None:
            return aug_img_np, self.y[idx]
        else:
            return aug_img_np


CLASSES = ['apple', 'baseballbat', 'basketball', 'clock', 'compass', 'cookie', 'donut', 'ladder', 'mountain', 'pizza', 'rabbit', 'soccerball', 'spider', 't-shirt', 'wheel']

train_transforms = T.Compose([
    T.RandomAffine(degrees=2, translate=(0.1, 0.1)),
    T.ToTensor(),
    T.Normalize((0.5,), (0.5,))
])

full_train_dataset = QuickDrawDataset(TRAIN_FILE, mode='train', transform=train_transforms)
NUM_CLASSES = len(full_train_dataset.classes)

train_size = int(0.8 * len(full_train_dataset))
val_size = len(full_train_dataset) - train_size
train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Train samples: {len(train_dataset)} | Validation samples: {len(val_dataset)}")

INPUT_SIZE = 784


class PancakeNetwork(nn.Module):
    def __init__(self, input_size=INPUT_SIZE, num_classes=15):
        super(PancakeNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 2048),
            nn.BatchNorm1d(2048),
            nn.GELU(),
            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x)


class TowerNetwork(nn.Module):
    def __init__(self, input_size=INPUT_SIZE, num_classes=15):
        super(TowerNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x)


def train_model(model, train_loader, val_loader, epochs, lr, label=None):
    optimizer = Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_accs, val_accs, train_losses = [], [], []

    for epoch in range(epochs):
        model.train()
        total_acc, total_loss = 0, 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)

            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item() * batch_x.size(0)
            total_acc += (output.argmax(dim=1) == batch_y).sum().item()

        scheduler.step()

        train_acc = total_acc / len(train_loader.dataset)
        train_loss = total_loss / len(train_loader.dataset)
        train_accs.append(train_acc)
        train_losses.append(train_loss)

        model.eval()
        val_accuracy = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
                output = model(batch_x)
                val_accuracy += (output.argmax(dim=1) == batch_y).sum().item()

        val_acc = val_accuracy / len(val_loader.dataset)
        val_accs.append(val_acc)

        print(f"[{label}] Epoch {epoch + 1}/{epochs} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Loss: {train_loss:.5f}")

    return train_accs, val_accs, train_losses


pancake_model = PancakeNetwork().to(DEVICE)
tower_model = TowerNetwork().to(DEVICE)
print(f"Tower Paramerters: {sum(p.numel() for p in tower_model.parameters() if p.requires_grad)}")
print(f"Pancake Paramerters: {sum(p.numel() for p in pancake_model.parameters() if p.requires_grad)}")

tower_train_accs, tower_val_accs, tower_losses = train_model(
    tower_model, train_loader, val_loader, epochs=EPOCHS, lr=0.001, label="Tower"
)
pancake_train_accs, pancake_val_accs, pancake_losses = train_model(
    pancake_model, train_loader, val_loader, epochs=EPOCHS, lr=0.001, label="Pancake"
)
fig, axes = plt.subplots(1, 2, figsize=(18, 5))
axes[0].plot(pancake_train_accs, label='Train')
axes[0].plot(pancake_val_accs, label='Val')
axes[0].set_title('Pancake Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()

axes[1].plot(tower_train_accs, label='Train')
axes[1].plot(tower_val_accs, label='Val')
axes[1].set_title('Tower Accuracy')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].legend()


plt.tight_layout()
plt.savefig('curves.png', dpi=200)
plt.show()

print("\nFinal Validation Accuracies:")
print(f"  Pancake:  {pancake_val_accs[-1]:.4f}")
print(f"  Tower:    {tower_val_accs[-1]:.4f}")
