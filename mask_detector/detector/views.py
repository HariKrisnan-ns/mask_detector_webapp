from django.shortcuts import render
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps
import numpy as np
import os

# Load model & labels
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "keras_model.h5")
LABELS_PATH = os.path.join(os.path.dirname(__file__), "model", "labels.txt")

model = load_model(MODEL_PATH, compile=False)
class_names = open(LABELS_PATH, "r").readlines()

def home(request):
    return render(request, "home.html")

def process_image_and_predict(uploaded_file):
    """Process image and return prediction label."""
    image = Image.open(uploaded_file).convert("RGB")
    size = (224, 224)
    image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

    image_array = np.asarray(image)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
    data = np.expand_dims(normalized_image_array, axis=0)

    prediction = model.predict(data)
    index_pred = np.argmax(prediction)
    return class_names[index_pred].strip()

def get_result_message(label):
    """Map label to user-friendly message and style."""
    if label == "0 With_Mask":
        return {
            "message": "✅ This person is wearing a mask",
            "color_class": "bg-green-50 border-green-300 text-green-700"
        }
    elif label == "1 Without_Mask":
        return {
            "message": "❌ This person is not wearing a mask",
            "color_class": "bg-red-50 border-red-300 text-red-700"
        }
    else:
        return {
            "message": "This is a random object, not a person",
            "color_class": "bg-red-50 border-red-300 text-red-700"
        }

def upload_image(request):
    context = {}
    if request.method == "POST":
        label = process_image_and_predict(request.FILES["image"])
        context.update(get_result_message(label))
    return render(request, "upload.html", context)

def camera_page(request):
    return render(request, "camera.html")

def predict_image(request):
    context = {}
    if request.method == "POST":
        label = process_image_and_predict(request.FILES["image"])
        context.update(get_result_message(label))
    return render(request, "camera.html", context)
