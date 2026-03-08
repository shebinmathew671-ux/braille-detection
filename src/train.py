"""
train.py

Training script for Braille Detection using Faster R-CNN
"""

import torch
import matplotlib.pyplot as plt
import os
from torch.utils.data import DataLoader

from dataset import BrailleDataset
from model import get_model


# ------------------------------------------------
# Dataset Paths
# ------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "train")
VALID_DIR = os.path.join(BASE_DIR, "dataset", "valid")


# ------------------------------------------------
# Training Parameters
# ------------------------------------------------

NUM_CLASSES = 27   # 26 letters + background
BATCH_SIZE = 2
EPOCHS = 15
LR = 0.005


# ------------------------------------------------
# Device
# ------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)


# ------------------------------------------------
# Load Dataset
# ------------------------------------------------

train_dataset = BrailleDataset(TRAIN_DIR)
valid_dataset = BrailleDataset(VALID_DIR)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(valid_dataset))


def collate_fn(batch):
    return tuple(zip(*batch))


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=1,
    shuffle=False,
    collate_fn=collate_fn
)


# ------------------------------------------------
# Load Model
# ------------------------------------------------

model = get_model(NUM_CLASSES)

model.to(device)


# ------------------------------------------------
# Optimizer
# ------------------------------------------------

params = [p for p in model.parameters() if p.requires_grad]

optimizer = torch.optim.SGD(
    params,
    lr=LR,
    momentum=0.9,
    weight_decay=0.0005
)


# ------------------------------------------------
# Training Loop
# ------------------------------------------------

loss_history = []

for epoch in range(EPOCHS):

    model.train()

    epoch_loss = 0

    for images, targets in train_loader:

        images = [img.to(device) for img in images]

        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)

        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()

        losses.backward()

        optimizer.step()

        epoch_loss += losses.item()

    loss_history.append(epoch_loss)

    print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {epoch_loss:.4f}")


# ------------------------------------------------
# Plot Training Loss
# ------------------------------------------------

plt.figure()

plt.plot(loss_history)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title("Training Loss Curve")

plt.savefig("training_loss.png")

plt.show()


# ------------------------------------------------
# Save Model
# ------------------------------------------------

model_path = os.path.join(BASE_DIR, "braille_model.pth")

torch.save(model.state_dict(), model_path)

print("Model saved successfully at:", model_path)