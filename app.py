from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import os
from werkzeug.utils import secure_filename
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# ================= CONFIG =================
IMAGE_SIZE = 256

CLASS_NAMES = [
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy"
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "1.keras")

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")

# ================= APP =================
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ================= LOAD MODEL =================
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model Loaded Successfully!")

# ================= PREDICT =================
def predict_image(img_path):

    img = Image.open(img_path).convert("RGB")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))

    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)

    predicted_class = CLASS_NAMES[np.argmax(predictions[0])]
    confidence = float(np.max(predictions[0])) * 100

    disease = predicted_class.split("___")[-1]

    return disease, round(confidence, 2)


# ================= ROUTES =================
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["file"]

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    file.save(filepath)

    disease, confidence = predict_image(filepath)

    return jsonify({
        "prediction": disease,
        "confidence": confidence,
        "image": "/static/uploads/" + filename
    })


# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)