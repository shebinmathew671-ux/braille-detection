import torch
import cv2
import os
import numpy as np
import torchvision

from model import get_model


# --------------------------------------------
# Classes
# --------------------------------------------

classes = [
"__background__",
"A","B","C","D","E","F","G","H","I","J",
"K","L","M","N","O","P","Q","R","S","T",
"U","V","W","X","Y","Z"
]


# --------------------------------------------
# Device
# --------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------
# Load Model
# --------------------------------------------

model = get_model(len(classes))

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(BASE_DIR, "braille_model.pth")

model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))

model.to(device)

model.eval()


# --------------------------------------------
# Load Image
# --------------------------------------------

image_path = os.path.join(BASE_DIR, "test.png")

image = cv2.imread(image_path)

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

tensor = torch.tensor(rgb, dtype=torch.float32).permute(2,0,1) / 255

tensor = tensor.unsqueeze(0).to(device)


# --------------------------------------------
# Predict
# --------------------------------------------

with torch.no_grad():

    outputs = model(tensor)


boxes = outputs[0]["boxes"]
labels = outputs[0]["labels"]
scores = outputs[0]["scores"]


# --------------------------------------------
# Light NMS (important for Braille)
# --------------------------------------------

keep = torchvision.ops.nms(boxes, scores, 0.1)

boxes = boxes[keep].cpu().numpy()
labels = labels[keep].cpu().numpy()
scores = scores[keep].cpu().numpy()


# --------------------------------------------
# Filter predictions
# --------------------------------------------

detections = []

for box, label, score in zip(boxes, labels, scores):

    if score > 0.4:

        x1,y1,x2,y2 = box.astype(int)

        letter = classes[label]

        detections.append((x1,y1,letter))

        # draw bounding box
        cv2.rectangle(image,(x1,y1),(x2,y2),(0,255,0),2)

        label_text = f"{letter} ({score:.2f})"

        cv2.putText(
            image,
            label_text,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0,255,0),
            2
        )


# --------------------------------------------
# Row-wise grouping
# --------------------------------------------

detections = sorted(detections, key=lambda x: x[1])

rows = []
current_row = []
current_y = detections[0][1]

for d in detections:

    if abs(d[1] - current_y) < 60:
        current_row.append(d)
    else:
        rows.append(current_row)
        current_row = [d]
        current_y = d[1]

rows.append(current_row)


# --------------------------------------------
# Sort left → right + word spacing
# --------------------------------------------

final_text = []

for row in rows:

    letters = sorted(row, key=lambda x: x[0])

    word = ""
    prev_x = None

    for r in letters:

        x = r[0]

        if prev_x is not None and abs(x - prev_x) > 80:
            word += " "

        word += r[2]
        prev_x = x

    final_text.append(word)


# --------------------------------------------
# Print detected text
# --------------------------------------------

print("\nDetected Text:\n")

for line in final_text:
    print(line)


# --------------------------------------------
# Save prediction image
# --------------------------------------------

output_path = os.path.join(BASE_DIR, "prediction_output.png")

cv2.imwrite(output_path, image)

print("\nPrediction image saved at:", output_path)


# --------------------------------------------
# Show result
# --------------------------------------------

cv2.imshow("Prediction", image)

cv2.waitKey(0)

cv2.destroyAllWindows()