"""
model.py

Creates the Faster R-CNN model for Braille detection.
"""

import torchvision


def get_model(num_classes):
    """
    Creates Faster R-CNN model.

    Parameters
    ----------
    num_classes : int
        Number of classes including background
    """

    # Load pretrained FasterRCNN
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        pretrained=True
    )

    # Get input features of classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features

    # Replace classifier head
    model.roi_heads.box_predictor = \
        torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
            in_features,
            num_classes
        )

    return model