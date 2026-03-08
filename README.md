# Braille Text Detection using Deep Learning

This project builds an **end-to-end Braille detection and recognition system** using **Faster R-CNN (ResNet50-FPN)**.

The model detects Braille cells in an image and converts them into readable text.

The system is capable of detecting **Braille alphabets A-Z** and reconstructing full words.

---

## Project Features

• Detect Braille characters using **Faster R-CNN**

• Custom **PyTorch Dataset Loader**

• Pascal VOC XML annotation support

• Row-wise Braille text reconstruction

• Confidence score visualization

• Training loss visualization

• IoU based detection accuracy evaluation

• Bounding box visualization

---

## Model Architecture

The project uses:

Faster R-CNN + ResNet50 + Feature Pyramid Network (FPN)

Steps:

1. Image input
2. Region Proposal Network (detect Braille cells)
3. ROI Pooling
4. Classifier Head (predict Braille letter)
5. Non-Maximum Suppression
6. Text reconstruction


