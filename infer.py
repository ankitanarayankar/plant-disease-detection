# infer.py
import tensorflow as tf
import numpy as np
import json
from tensorflow.keras.preprocessing import image
from pathlib import Path
import sys

MODEL_PATH = "saved_models/tomato_model_best.keras"
CLASS_PATH = "saved_models/class_names.json"
IMG_SIZE = (224,224)

# check files
if not Path(MODEL_PATH).exists():
    print("Model not found:", MODEL_PATH)
    sys.exit(1)

if not Path(CLASS_PATH).exists():
    print("class_names.json not found")
    sys.exit(1)

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

def predict(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    preds = model.predict(x)[0]

    idx = int(np.argmax(preds))
    cls = class_names[idx]
    prob = float(preds[idx])

    return cls, prob, preds.tolist()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python infer.py <image_path>")
        sys.exit(1)

    img_path = sys.argv[1]
    cls, prob, _ = predict(img_path)
    print(f"Prediction: {cls} ({prob*100:.2f}%)")
