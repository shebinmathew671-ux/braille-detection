import torch
import os
import numpy as np
from torch.utils.data import DataLoader

from dataset import BrailleDataset
from model import get_model


# --------------------------------------------
# Device
# --------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------
# Dataset Paths
# --------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VALID_DIR = os.path.join(BASE_DIR, "dataset", "valid")


# --------------------------------------------
# Load Dataset
# --------------------------------------------

dataset = BrailleDataset(VALID_DIR)

def collate_fn(batch):
    return tuple(zip(*batch))

loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)


# --------------------------------------------
# Load Model
# --------------------------------------------

NUM_CLASSES = 27

model = get_model(NUM_CLASSES)

model_path = os.path.join(BASE_DIR, "braille_model.pth")

model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))

model.to(device)

model.eval()


# --------------------------------------------
# IoU Calculation
# --------------------------------------------

def compute_iou(boxA, boxB):

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)

    boxAArea = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    boxBArea = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])

    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)

    return iou


# --------------------------------------------
# Evaluation
# --------------------------------------------

total_gt = 0
correct = 0

with torch.no_grad():

    for images, targets in loader:

        images = [img.to(device) for img in images]

        outputs = model(images)

        pred_boxes = outputs[0]["boxes"].cpu().numpy()
        pred_labels = outputs[0]["labels"].cpu().numpy()

        gt_boxes = targets[0]["boxes"].numpy()
        gt_labels = targets[0]["labels"].numpy()

        total_gt += len(gt_labels)

        for gt_box, gt_label in zip(gt_boxes, gt_labels):

            for p_box, p_label in zip(pred_boxes, pred_labels):

                iou = compute_iou(gt_box, p_box)

                if iou > 0.5 and p_label == gt_label:

                    correct += 1
                    break


accuracy = correct / total_gt

print("\nDetection Accuracy:", accuracy)