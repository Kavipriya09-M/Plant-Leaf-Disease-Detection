"""
train_model.py
--------------
Trains a MobileNetV2-based plant leaf disease classifier on the
PlantVillage dataset and saves the result as:

    model/plant_leaf_model.keras

Usage:
    python train_model.py

Requirements:
    pip install tensorflow pillow numpy

Dataset folder structure expected:
    PlantVillage/
        Apple___Apple_scab/   (image files inside)
        Apple___healthy/
        Tomato___Early_blight/
        ...
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ── Settings ──────────────────────────────────────────────────
DATASET_DIR  = 'PlantVillage'   # folder with disease sub-folders
MODEL_SAVE   = os.path.join('model', 'plant_leaf_model.keras')
IMAGE_SIZE   = (224, 224)
BATCH_SIZE   = 32
EPOCHS       = 10               # increase for better accuracy
LEARNING_RATE = 0.0001

# ── Check dataset exists ───────────────────────────────────────
if not os.path.isdir(DATASET_DIR):
    print(f"\n❌  Dataset folder '{DATASET_DIR}' not found.")
    print("   Download it from: https://www.kaggle.com/datasets/emmarex/plantdisease")
    print("   Extract it so that the 'PlantVillage' folder is next to train_model.py\n")
    exit(1)

# ── Data generators ───────────────────────────────────────────
print("\n📂  Loading dataset from:", DATASET_DIR)

datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1,
)

train_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True,
)

val_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False,
)

NUM_CLASSES = len(train_gen.class_indices)
print(f"✅  Found {NUM_CLASSES} classes, {train_gen.samples} training images, {val_gen.samples} validation images.\n")

# ── Print class → index mapping so you can verify ─────────────
print("📋  Class mapping (first 5):")
for name, idx in list(train_gen.class_indices.items())[:5]:
    print(f"   [{idx}] {name}")
print("   ...\n")

# ── Build model (MobileNetV2 + custom head) ────────────────────
print("🏗️   Building MobileNetV2 model …")
base_model = MobileNetV2(
    input_shape=(*IMAGE_SIZE, 3),
    include_top=False,
    weights='imagenet',
)
base_model.trainable = False   # freeze pretrained layers

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(NUM_CLASSES, activation='softmax'),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy'],
)

model.summary()

# ── Callbacks ─────────────────────────────────────────────────
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=3,
        restore_best_weights=True,
        verbose=1,
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        verbose=1,
    ),
]

# ── Train ─────────────────────────────────────────────────────
print(f"\n🚀  Training for up to {EPOCHS} epochs …\n")
history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    callbacks=callbacks,
)

# ── Save ──────────────────────────────────────────────────────
os.makedirs('model', exist_ok=True)
model.save(MODEL_SAVE)
print(f"\n✅  Model saved to: {MODEL_SAVE}")

# ── Save class names in the same order as training ────────────
class_names_path = os.path.join('model', 'class_names.txt')
with open(class_names_path, 'w') as f:
    for name, idx in sorted(train_gen.class_indices.items(), key=lambda x: x[1]):
        f.write(name + '\n')
print(f"✅  Class names saved to: {class_names_path}")

# ── Final accuracy ────────────────────────────────────────────
final_val_acc = max(history.history['val_accuracy']) * 100
print(f"\n🎯  Best validation accuracy: {final_val_acc:.2f}%")
print("\n🎉  Done! You can now run:  python app.py\n")
