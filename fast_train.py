import os
import glob
import pickle
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier

DATASET_DIR = 'PlantVillage'
MODEL_DIR = 'model'
MODEL_PATH = os.path.join(MODEL_DIR, 'fast_model.pkl')
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, 'class_names.txt')

if not os.path.exists(DATASET_DIR):
    print(f"Dataset directory '{DATASET_DIR}' not found!")
    exit(1)

print("Starting Fast Training Setup...")
classes = sorted([d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d))])

X = []
y = []

# Load a max of 80 images per class to keep training very fast (takes seconds)
MAX_IMAGES_PER_CLASS = 80
IMAGE_SIZE = (64, 64)

print("Loading and preprocessing images...")
for class_idx, class_name in enumerate(classes):
    class_path = os.path.join(DATASET_DIR, class_name)
    image_paths = glob.glob(os.path.join(class_path, '*.*'))
    # Filter only supported images
    image_paths = [p for p in image_paths if p.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    selected_count = min(MAX_IMAGES_PER_CLASS, len(image_paths))
    print(f"  - [{class_idx:02d}] {class_name}: Loading {selected_count}/{len(image_paths)} images...")
    
    for img_path in image_paths[:MAX_IMAGES_PER_CLASS]:
        try:
            img = Image.open(img_path).convert('RGB')
            img = img.resize(IMAGE_SIZE)
            img_arr = np.array(img, dtype=np.float32) / 255.0
            X.append(img_arr.flatten())
            y.append(class_idx)
        except Exception as e:
            continue

X = np.array(X)
y = np.array(y)

print(f"\nData loading finished. Total images loaded: {len(X)}. Features per image: {X.shape[1]}")

print("Training Random Forest Classifier (running parallel on CPU cores)...")
clf = RandomForestClassifier(n_estimators=80, max_depth=15, random_state=42, n_jobs=-1)
clf.fit(X, y)
print("Training completed successfully!")

# Ensure model directory exists
os.makedirs(MODEL_DIR, exist_ok=True)

# Save the sklearn model using pickle
with open(MODEL_PATH, 'wb') as f:
    pickle.dump(clf, f)
print(f"Saved fast model to: {MODEL_PATH}")

# Save the exact order of class names
with open(CLASS_NAMES_PATH, 'w') as f:
    for name in classes:
        f.write(name + '\n')
print(f"Saved class names to: {CLASS_NAMES_PATH}")
