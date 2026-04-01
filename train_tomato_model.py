import os
import json
import tensorflow as tf
from tensorflow.keras import layers

DATA_DIR = 'dataset'  # dataset/<class>/
IMG_SIZE = (224, 224)
BATCH = 32
EPOCHS = 15
SAVED_DIR = 'saved_models'

os.makedirs(SAVED_DIR, exist_ok=True)

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH,
    validation_split=0.2,
    subset='training',
    seed=123
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH,
    validation_split=0.2,
    subset='validation',
    seed=123
)

class_names = train_ds.class_names
num_classes = len(class_names)

base = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,), include_top=False, weights='imagenet'
)
base.trainable = False

inputs = layers.Input(shape=IMG_SIZE + (3,))
x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(128, activation='relu')(x)
outputs = layers.Dense(num_classes, activation='softmax')(x)

model = tf.keras.Model(inputs, outputs)
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        os.path.join(SAVED_DIR, 'tomato_model.h5'),
        save_best_only=True,
        monitor='val_accuracy',
        mode='max'
    ),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3),
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
]

history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

# 👉 Save final model
model.save(os.path.join(SAVED_DIR, 'tomato_model.h5'))

# 👉 STEP 2: Save class names (PLACE IT HERE)
with open(os.path.join(SAVED_DIR, 'class_names.json'), 'w') as f:
    json.dump(class_names, f, indent=4)

print('✅ Model trained and saved to', SAVED_DIR)
