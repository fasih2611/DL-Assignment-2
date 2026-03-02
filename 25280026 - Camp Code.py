# %%
from torch.optim import NAdam
from torch.optim import RAdam
from torch.optim import AdamW
from sympy import false
import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as T
from torch.utils.data import Subset
from PIL import Image
from skimage.feature import hog
from sklearn.metrics import confusion_matrix
import seaborn as sns

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATA_DIR = './processed_data' 
TRAIN_FILE = os.path.join(DATA_DIR, 'quickdraw_train.npz')
TEST_FILE = os.path.join(DATA_DIR, 'quickdraw_test.npz')

BATCH_SIZE = 256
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
        img_np  = self.x[idx].reshape(28, 28)
        img_pil = Image.fromarray(img_np, mode='L')

        if self.transform:
            img_pil = self.transform(img_pil)

        if isinstance(img_pil, torch.Tensor):
            aug_img_np = img_pil.squeeze().cpu().numpy()
        else:
            aug_img_np = np.array(img_pil)

        hog_features = hog(aug_img_np, orientations=9,
                        pixels_per_cell=(5, 5), cells_per_block=(2, 2),
                        visualize=False)

        raw_pixels = aug_img_np.flatten().astype(np.float32)
        features = np.concatenate([hog_features, raw_pixels])
        features = torch.tensor(features, dtype=torch.float32)

        if self.y is not None:
            return features, self.y[idx]
        else:
            return features

# ==========================================
# 3. PREPARE DATALOADERS
# ==========================================

CLASSES = ['apple', 'baseballbat', 'basketball', 'clock', 'compass', 'cookie', 'donut', 'ladder', 'mountain', 'pizza', 'rabbit', 'soccerball', 'spider', 't-shirt', 'wheel']

train_transforms = T.Compose([
    T.RandomAffine(degrees=5, translate=(0.075, 0.075),scale=(0.9,1.1)), 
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


class Block(nn.Module):
    def __init__(self, in_features, out_features, dropout=0.1):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(in_features, out_features, bias=False),
            nn.BatchNorm1d(out_features),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Network(nn.Module):
    def __init__(self, dims, num_classes=15):
        super(Network, self).__init__()
        self.blocks = nn.ModuleList()
        for i in range(len(dims) - 1):
            self.blocks.append(Block(dims[i], dims[i+1]))
        
        self.classifier = nn.Linear(dims[-1], num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1) 
        for block in self.blocks:
            x = block(x)
        return self.classifier(x)


class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"

        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM, self).__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None: continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)
        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                p.data = self.state[p]["old_p"]
        self.base_optimizer.step()
        if zero_grad: self.zero_grad()

    def step(self, closure=None):
        raise NotImplementedError("Use `first_step` and `second_step` for standard loops.")

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack([
                ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
                for group in self.param_groups for p in group["params"]
                if p.grad is not None
            ]),
            p=2
        )
        return norm


# ==========================================
# 4. TRAINING
# ==========================================

LR = 0.0018 
current_dims = [1360, 256, 128, 128]
model = Network(current_dims).to(DEVICE)
print(sum(p.numel() for p in model.parameters() if p.requires_grad))

optimizer = SAM(
    model.parameters(), 
    base_optimizer=NAdam, 
    rho=0.2, 
    lr=LR, 
)
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

history = {
    'train_acc': [],
    'train_loss': [],
    'val_acc': [],
    'val_loss': [],
}
for epoch in range(EPOCHS):
    model.train()
    total_acc, total_loss = 0, 0
    
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
        
        optimizer.zero_grad()
        output = model(batch_x)
        loss = criterion(output, batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.first_step(zero_grad=True)
        
        criterion(model(batch_x), batch_y).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.second_step(zero_grad=True)
        
        total_loss += loss.item() * batch_x.size(0)
        total_acc += (output.argmax(dim=1) == batch_y).sum().item()

    train_acc  = total_acc  / len(train_loader.dataset)  # type: ignore
    train_loss = total_loss / len(train_loader.dataset)  # type: ignore

    model.eval()
    val_acc_sum, val_loss_sum = 0, 0
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            output = model(batch_x)
            v_loss = criterion(output, batch_y)
            val_loss_sum += v_loss.item() * batch_x.size(0)
            val_acc_sum  += (output.argmax(dim=1) == batch_y).sum().item()

    val_acc  = val_acc_sum  / len(val_loader.dataset)  # type: ignore
    val_loss = val_loss_sum / len(val_loader.dataset)  # type: ignore

    history['train_acc'].append(train_acc)
    history['train_loss'].append(train_loss)
    history['val_acc'].append(val_acc)
    history['val_loss'].append(val_loss)

    print(f"Epoch {epoch+1:>3}/{EPOCHS} | "
          f"Train Acc: {train_acc:.4f}  Loss: {train_loss:.5f} | "
          f"Val Acc: {val_acc:.4f}  Loss: {val_loss:.5f}")

print(f"\nFinal Validation Accuracy: {history['val_acc'][-1]:.4f}")

def plot_training_curves(history, save_path='training_curves.png'):
    epochs = range(1, len(history['train_acc']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Training History', fontsize=14, fontweight='bold')

    ax1.plot(epochs, history['train_acc'], label='Train', color='steelblue', linewidth=2)
    ax1.plot(epochs, history['val_acc'],   label='Validation', color='coral', linewidth=2)
    ax1.set_title('Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    best_val_epoch = int(np.argmax(history['val_acc'])) + 1
    best_val_acc   = max(history['val_acc'])
    ax1.axvline(best_val_epoch, color='coral', linestyle='--', alpha=0.6,
                label=f'Best val @ epoch {best_val_epoch}')
    ax1.annotate(f'{best_val_acc:.4f}',
                 xy=(best_val_epoch, best_val_acc),
                 xytext=(best_val_epoch + 1, best_val_acc - 0.02),
                 arrowprops=dict(arrowstyle='->', color='coral'),
                 color='coral', fontsize=9)

    ax2.plot(epochs, history['train_loss'], label='Train', color='steelblue', linewidth=2)
    ax2.plot(epochs, history['val_loss'],   label='Validation', color='coral', linewidth=2)
    ax2.set_title('Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Training curves saved to '{save_path}'")

plot_training_curves(history)


# ==========================================
# PLOT: Confusion Matrix
# ==========================================

def plot_confusion_matrix(model, loader, class_names, device, save_path='confusion_matrix.png'):
    model.eval()
    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            outputs = model(batch_x)
            preds   = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(batch_y.numpy())

    cm = confusion_matrix(all_labels, all_preds)

    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle('Confusion Matrix — Validation Set', fontsize=14, fontweight='bold')

    for ax, data, title, fmt in zip(
        axes,
        [cm,      cm_norm],
        ['Counts', 'Normalised (%)'],
        ['d',      '.1f'],
    ):
        sns.heatmap(
            data,
            annot=True,
            fmt=fmt,
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            linewidths=0.5,
            ax=ax,
        )
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('Predicted Label', fontsize=10)
        ax.set_ylabel('True Label', fontsize=10)
        ax.tick_params(axis='x', rotation=45)
        ax.tick_params(axis='y', rotation=0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Confusion matrix saved to '{save_path}'")

    # Per-class accuracy summary
    print("\nPer-class accuracy:")
    for i, cls in enumerate(class_names):
        print(f"  {cls:<15} {cm_norm[i, i]:.1f}%")

plot_confusion_matrix(model, val_loader, CLASSES, DEVICE)


# ==========================================
# 5. INFERENCE & LEADERBOARD VERIFICATION
# ==========================================
print("\n" + "="*40)
print("   GENERATING SUBMISSION FILE")
print("="*40)
test_transforms = T.Compose([
    T.ToTensor(),
    T.Normalize((0.5,), (0.5,))
])

test_dataset = QuickDrawDataset(TEST_FILE, mode='test', transform=test_transforms)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

def get_predictions(model, loader):
    model.eval()
    model.to(DEVICE)
    preds = []
    with torch.no_grad():
        for batch in loader:
            X = batch.to(DEVICE)
            outputs = model(X)
            _, predicted = torch.max(outputs, 1)
            preds.extend(predicted.cpu().numpy())
    return preds

print("Running inference on test set...")
predictions = get_predictions(model, test_loader)

submission_file = "submission.txt"
print(f"Saving predictions to '{submission_file}'...")
with open(submission_file, "w") as f:
    f.write(",".join(map(str, predictions)))
print(f"-> Copy & paste the results of this file to the portal.")

def print_model_size(model):
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel Statistics:")
    print(f"  Total Parameters: {total_params:,}")
    if total_params > 3000000:
        print("  ⚠️ WARNING: You are over the 3M parameter limit!")
    else:
        print("  ✅ Parameter count is within limits.")

print_model_size(model)
