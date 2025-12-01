import os
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input

# ========== CONFIG ==========
UPLOAD_FOLDER = "static/uploads"
IMG_SIZE = 255
MODEL_PATH = "Models/final_model.h5"  # <- keep your saved model here

# Class names (order must match your training)
CLASS_NAMES = ['No DR', 'Mild', 'Moderate', 'Moderate', 'Severe', 'Proliferative'][:5]
# (Above line ensures we only have exactly 5 labels in case of typo)

# ========== FLASK APP ==========
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ========== LOAD MODEL ONCE ==========
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded!")

num_outputs = model.output_shape[-1]  # to detect softmax vs regression


# ========== HELPER FUNCTION ==========
def predict_image(image_path):
    """Read image, preprocess, run model, and return label + extra info."""
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return None, None, None

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))

    img_array = img_resized.astype("float32")
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)
    # CASE 1: Classification model: Dense(5, softmax)
    if num_outputs == 5:
        probs = tf.nn.softmax(preds[0]).numpy()
        class_idx = int(np.argmax(probs))
        confidence = float(probs[class_idx])
        label = CLASS_NAMES[class_idx]
        extra = f"{confidence * 100:.1f}% confidence"
    # CASE 2: Regression model: Dense(1, linear)
    elif num_outputs == 1:
        raw = float(preds[0][0])
        class_idx = int(np.clip(round(raw), 0, 4))
        label = CLASS_NAMES[class_idx]
        extra = f"Raw score: {raw:.2f}"
    else:
        label = "Unknown"
        class_idx = None
        extra = "Unsupported output layer."

    return label, class_idx, extra


# ========== ROUTES ==========
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            return redirect(request.url)

        file = request.files["file"]
        if file.filename == "":
            return redirect(request.url)

        if file:
            # Unique filename
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            ext = os.path.splitext(file.filename)[1]
            filename = f"uploaded_{ts}{ext}"
            save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(save_path)

            # Predict
            label, class_idx, extra = predict_image(save_path)

            return render_template(
                "index.html",
                uploaded_image=url_for("static", filename=f"uploads/{filename}"),
                prediction=label,
                extra_info=extra,
            )

    # GET request → empty page
    return render_template("index.html", uploaded_image=None, prediction=None, extra_info=None)


if __name__ == "__main__":
    app.run(debug=True)
