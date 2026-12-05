import cv2
import joblib
import numpy as np

from pathlib import Path
from functools import lru_cache
from skimage.feature import hog, graycomatrix, graycoprops

MODEL_DIR = Path(__file__).resolve().parent / "ml_models"

SCALER_PATH = MODEL_DIR / "scaler_hog_color_glcm.pkl"
SVM_PATH = MODEL_DIR / "svm_C_0001.pkl"

@lru_cache(maxsize=1)
def load_models():

    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Scaler tidak ditemukan: {SCALER_PATH}"
        )

    if not SVM_PATH.exists():
        raise FileNotFoundError(
            f"Model SVM tidak ditemukan: {SVM_PATH}"
        )

    scaler = joblib.load(SCALER_PATH)
    svm_model = joblib.load(SVM_PATH)

    return scaler, svm_model

def preprocess_image(image_bytes):

    image_array = np.frombuffer(image_bytes, dtype=np.uint8)

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("Gambar tidak dapat dibaca.")

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image_rgb = cv2.resize(
        image_rgb,
        (128, 128)
    )

    image_gray = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2GRAY
    )

    return image_rgb, image_gray

def extract_hog(image_gray):

    features = hog(
        image_gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features.astype(np.float32)


def extract_color_histogram(image_rgb):

    features = []

    for channel in range(3):

        hist = cv2.calcHist(
            [image_rgb],
            [channel],
            None,
            [32],
            [0, 256]
        )

        hist = cv2.normalize(
            hist,
            hist
        ).flatten()

        features.extend(hist)

    return np.array(
        features,
        dtype=np.float32
    )

def extract_glcm(image_gray):

    image_quantized = (
        image_gray // 8
    ).astype(np.uint8)

    glcm = graycomatrix(
        image_quantized,
        distances=[1],
        angles=[
            0,
            np.pi / 4,
            np.pi / 2,
            3 * np.pi / 4
        ],
        levels=32,
        symmetric=True,
        normed=True
    )

    properties = [
        "contrast",
        "homogeneity",
        "energy",
        "correlation"
    ]

    features = []

    for prop in properties:

        values = graycoprops(
            glcm,
            prop
        )

        features.append(values.mean())

    return np.array(
        features,
        dtype=np.float32
    )

def predict_waste(image_bytes):

    scaler, svm_model = load_models()
    image_rgb, image_gray = preprocess_image(
        image_bytes
    )
    hog_features = extract_hog(image_gray)

    color_features = extract_color_histogram(
        image_rgb
    )

    glcm_features = extract_glcm(image_gray)
    combined_features = np.concatenate([
        hog_features,
        color_features,
        glcm_features
    ])

    if len(combined_features) != 8200:
        raise ValueError(
            f"Jumlah fitur tidak sesuai: "
            f"{len(combined_features)}"
        )

    features = combined_features.reshape(1, -1)

    scaled_features = scaler.transform(features)


    prediction = svm_model.predict(
        scaled_features
    )[0]

    return {
        "label": str(prediction),
        "feature_count": len(combined_features)
    }
