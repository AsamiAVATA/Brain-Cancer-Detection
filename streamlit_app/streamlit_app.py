"""Brain Tumor Detection — Streamlit front end.

Uses the same preprocessing as the Flask app (224x224 RGB, scaled to [0,1],
single sigmoid output, threshold 0.5). Model files are read from ./models,
or downloaded once from a Google Drive folder given in the MODELS_DRIVE_URL
secret.
"""
import os
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

IMG_SIZE = 224
MODELS_DIR = Path(__file__).parent / "models"

MODEL_INFO = {
    "MobileNetV2": {"file": "final_mobilenet_model.h5", "accuracy": 0.8039,
                    "desc": "Lightweight, fastest to load"},
    "VGG16": {"file": "final_vgg16_model.h5", "accuracy": 0.8431,
              "desc": "Most accurate, heavier"},
}

st.set_page_config(page_title="Brain Tumor Detection", page_icon="🧠", layout="centered")


def ensure_models():
    """Download the models folder from Google Drive if it isn't present."""
    if any(MODELS_DIR.glob("*.h5")):
        return
    url = st.secrets.get("MODELS_DRIVE_URL", os.getenv("MODELS_DRIVE_URL", ""))
    if not url:
        st.error("Model files not found and MODELS_DRIVE_URL is not set.")
        st.stop()
    import gdown
    MODELS_DIR.mkdir(exist_ok=True)
    with st.spinner("Downloading models (first run only)…"):
        if "folders" in url:
            gdown.download_folder(url, output=str(MODELS_DIR), quiet=True)
        else:
            import re
            m = re.search(r"/d/([\w-]+)|[?&]id=([\w-]+)", url)
            file_id = (m.group(1) or m.group(2)) if m else url
            out = gdown.download(f"https://drive.google.com/uc?id={file_id}",
                                 output=str(MODELS_DIR / "models.zip"), quiet=True)
            if not out:
                st.error("Could not download models from Google Drive. "
                         "Make sure the file is shared as 'Anyone with the link'.")
                st.stop()
            import zipfile
            with zipfile.ZipFile(MODELS_DIR / "models.zip") as z:
                z.extractall(MODELS_DIR / "_unzipped")
            (MODELS_DIR / "models.zip").unlink(missing_ok=True)
    # Flatten: move every .h5 found anywhere under models/ to models/
    for f in list(MODELS_DIR.rglob("*.h5")):
        if f.parent != MODELS_DIR:
            f.rename(MODELS_DIR / f.name)


def build_model(name: str):
    """Rebuild the training architecture (Brain_Tumor_Detection_Complete.ipynb).

    The .h5 files can't be rebuilt from their saved config by the current Keras
    (nested base model inside a Sequential), so we recreate the same network
    here and load only the weights.
    """
    from tensorflow.keras import Input, Sequential
    from tensorflow.keras.applications import MobileNetV2, VGG16
    from tensorflow.keras.layers import (BatchNormalization, Dense, Dropout,
                                         GlobalAveragePooling2D)

    shape = (IMG_SIZE, IMG_SIZE, 3)
    if name == "VGG16":
        base, n_trainable = VGG16(weights=None, include_top=False, input_shape=shape), 4
    else:
        base, n_trainable = MobileNetV2(weights=None, include_top=False, input_shape=shape), 20
    # Same freezing as in training, so the saved weight order matches
    for layer in base.layers[:-n_trainable]:
        layer.trainable = False

    return Sequential([
        Input(shape=shape),
        base,
        GlobalAveragePooling2D(),
        Dense(512, activation="relu"),
        BatchNormalization(),
        Dropout(0.5),
        Dense(256, activation="relu"),
        BatchNormalization(),
        Dropout(0.5),
        Dense(1, activation="sigmoid"),
    ])


@st.cache_resource(max_entries=1, show_spinner="Loading model…")
def get_model(name: str):
    # max_entries=1 keeps only one model in memory (free tier RAM is limited)
    path = MODELS_DIR / MODEL_INFO[name]["file"]
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found in models/")
    model = build_model(name)
    model.load_weights(str(path))
    return model


def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype="float32") / 255.0
    return np.expand_dims(arr, 0)


st.title("🧠 Brain Tumor Detection")
st.caption("Upload a brain MRI image to classify it as tumor / no tumor.")

ensure_models()

model_name = st.selectbox(
    "Model",
    list(MODEL_INFO),
    format_func=lambda m: f"{m} — {MODEL_INFO[m]['accuracy']:.1%} test acc. ({MODEL_INFO[m]['desc']})",
)
uploaded = st.file_uploader("MRI image", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded)
    col1, col2 = st.columns(2)
    col1.image(image, caption="Uploaded MRI", width="stretch")

    if col2.button("Analyze", type="primary", width="stretch"):
        try:
            model = get_model(model_name)
        except FileNotFoundError as e:
            st.error(str(e))
            st.stop()
        prob = float(model.predict(preprocess(image), verbose=0)[0][0])
        has_tumor = prob > 0.5
        conf = prob if has_tumor else 1 - prob
        if has_tumor:
            col2.error("### Tumor Detected")
        else:
            col2.success("### No Tumor Detected")
        col2.metric("Confidence", f"{conf:.1%}")
        col2.progress(conf)
        col2.caption(f"Model: {model_name}")

with st.expander("About"):
    st.markdown(
        "Binary classifier (tumor / no tumor) trained with transfer learning on a public "
        "Kaggle brain MRI dataset (64/16/20 train/val/test split, augmentation).\n\n"
        "**This is a portfolio demo, not a medical device.** Do not use it for diagnosis."
    )
