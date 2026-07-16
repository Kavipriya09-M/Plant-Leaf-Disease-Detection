import os
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from PIL import Image

app = Flask(__name__)

# ── Configuration ──────────────────────────────────────────────
UPLOAD_FOLDER = os.path.join('static', 'uploads')
MODEL_PATH     = os.path.join('model', 'plant_leaf_model.keras')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
IMAGE_SIZE = (224, 224)   # adjust to match your model's expected input

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB

# ── Class labels ──────────────────────────────────────────────
# Prefer the auto-generated file from train_model.py (preserves
# the exact order used during training). Fall back to the known
# PlantVillage 38-class order if the file doesn't exist yet.
_CLASS_NAMES_FILE = os.path.join('model', 'class_names.txt')

def _load_class_names():
    if os.path.isfile(_CLASS_NAMES_FILE):
        with open(_CLASS_NAMES_FILE, 'r') as f:
            names = [line.strip() for line in f if line.strip()]
        print(f'[INFO] Loaded {len(names)} class names from {_CLASS_NAMES_FILE}')
        return names
    # Fallback: standard PlantVillage 38-class order
    return [
        'Apple___Apple_scab', 'Apple___Black_rot',
        'Apple___Cedar_apple_rust', 'Apple___healthy',
        'Blueberry___healthy',
        'Cherry_(including_sour)___Powdery_mildew',
        'Cherry_(including_sour)___healthy',
        'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
        'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight',
        'Corn_(maize)___healthy',
        'Grape___Black_rot', 'Grape___Esca_(Black_Measles)',
        'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
        'Orange___Haunglongbing_(Citrus_greening)',
        'Peach___Bacterial_spot', 'Peach___healthy',
        'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy',
        'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
        'Raspberry___healthy', 'Soybean___healthy',
        'Squash___Powdery_mildew',
        'Strawberry___Leaf_scorch', 'Strawberry___healthy',
        'Tomato___Bacterial_spot', 'Tomato___Early_blight',
        'Tomato___Late_blight', 'Tomato___Leaf_Mold',
        'Tomato___Septoria_leaf_spot',
        'Tomato___Spider_mites Two-spotted_spider_mite',
        'Tomato___Target_Spot',
        'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
        'Tomato___Tomato_mosaic_virus', 'Tomato___healthy',
    ]

CLASS_NAMES = _load_class_names()

# ── Lazy-load model once ───────────────────────────────────────
_model = None

def get_model():
    global _model
    if _model is None:
        import tensorflow as tf
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_disease(image_path):
    """Load image, preprocess, and return predicted class name."""
    model = get_model()

    img = Image.open(image_path).convert('RGB')
    img = img.resize(IMAGE_SIZE)
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)   # shape (1, H, W, 3)

    predictions = model.predict(img_array)
    class_index  = int(np.argmax(predictions[0]))

    if class_index < len(CLASS_NAMES):
        return CLASS_NAMES[class_index]
    return f"Unknown_class_{class_index}"

# ── Routes ─────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Use PNG, JPG, JPEG, or WEBP.'}), 400

    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    filename    = secure_filename(file.filename)
    save_path   = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(save_path)

    try:
        disease = predict_disease(save_path)
        image_url = f'/static/uploads/{filename}'
        return jsonify({'disease': disease, 'image_url': image_url})
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

# ── Entry point ────────────────────────────────────────────────
if __name__ == '__main__':
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    app.run(debug=True)
