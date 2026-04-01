# train.py
import os, json
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping
from model import build_model, compile_model

DATA_DIR = 'data'
SAVED_DIR = 'saved_models'
BATCH = 32
IMG_SIZE = (224,224)
EPOCHS = 15

os.makedirs(SAVED_DIR, exist_ok=True)

train_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, 'train'),
    image_size=IMG_SIZE,
    batch_size=BATCH,
    shuffle=True
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, 'val'),
    image_size=IMG_SIZE,
    batch_size=BATCH,
    shuffle=False
)

class_names = train_ds.class_names
print("Class names:", class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

num_classes = len(class_names)
model = build_model(num_classes)
model = compile_model(model, lr=1e-3)

callbacks = [
    ModelCheckpoint(os.path.join(SAVED_DIR, 'tomato_model_best.keras'),
                    save_best_only=True, monitor='val_accuracy'),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3),
    EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

print("\n--- Fine-tuning MobileNetV2 last 30 layers ---")
base = model.get_layer('mobilenetv2_1.00_224')
base.trainable = True

for layer in base.layers[:-30]:
    layer.trainable = False

model = compile_model(model, lr=1e-5)

ft_history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=8,
    callbacks=callbacks
)

model.save(os.path.join(SAVED_DIR, 'tomato_model_final.keras'))

with open(os.path.join(SAVED_DIR, 'class_names.json'), 'w') as f:
    json.dump(class_names, f)

print("Training complete.")
