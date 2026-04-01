import tensorflow as tf
import json
import os

MODEL_PATH = "saved_models/tomato_model_final.keras"
CLASS_PATH = "saved_models/class_names.json"
DATA_DIR = "data/val"   # your validation folder
IMG_SIZE = (224, 224)

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Load validation dataset
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    image_size=IMG_SIZE,
    batch_size=32,
    shuffle=False
)

# Evaluate model
loss, accuracy = model.evaluate(val_ds)
print(f"\nModel Accuracy on Validation Set: {accuracy * 100:.2f}%")