"""
dataset.py

Custom PyTorch Dataset for Braille Detection
Reads images and Pascal VOC XML annotations
"""

import os
import cv2
import torch
import xml.etree.ElementTree as ET

from torch.utils.data import Dataset


class BrailleDataset(Dataset):

    def __init__(self, root_dir):
        """
        root_dir example:
        dataset/train
        dataset/valid
        dataset/test
        """

        self.root_dir = root_dir

        # collect all image files
        self.images = [f for f in os.listdir(root_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        self.images.sort()

        # braille classes
        self.classes = [
            "__background__",
            "A","B","C","D","E","F","G","H","I","J",
            "K","L","M","N","O","P","Q","R","S","T",
            "U","V","W","X","Y","Z"
        ]


    def __len__(self):
        return len(self.images)


    def __getitem__(self, idx):

        img_name = self.images[idx]

        img_path = os.path.join(self.root_dir, img_name)
        xml_path = img_path.replace(".jpg", ".xml")

        # ----------------------------
        # Load image
        # ----------------------------

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image = torch.tensor(image, dtype=torch.float32)
        image = image.permute(2, 0, 1) / 255.0


        # ----------------------------
        # Parse XML annotation
        # ----------------------------

        tree = ET.parse(xml_path)
        root = tree.getroot()

        boxes = []
        labels = []

        for obj in root.findall("object"):

            label = obj.find("name").text

            bbox = obj.find("bndbox")

            xmin = int(bbox.find("xmin").text)
            ymin = int(bbox.find("ymin").text)
            xmax = int(bbox.find("xmax").text)
            ymax = int(bbox.find("ymax").text)

            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(self.classes.index(label))


        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["image_id"] = torch.tensor([idx])

        return image, target