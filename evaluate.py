import tensorflow as tf
import os

DATA_DIR = 'data'
SAVED_DIR = 'saved_models'
IMG_SIZE = (224, 224)
BATCH = 32

# Load validation dataset
val_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, 'val'),
    image_size=IMG_SIZE,
    batch_size=BATCH,
    shuffle=False
)

# Load trained model
model = tf.keras.models.load_model(os.path.join(SAVED_DIR, 'tomato_model_final.keras'))

# Evaluate accuracy
loss, accuracy = model.evaluate(val_ds)

print(f"\nValidation Accuracy: {accuracy * 100:.2f}%")
print(f"Validation Loss: {loss:.4f}")
