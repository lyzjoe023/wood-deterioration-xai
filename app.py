# app.py  — Wood Deterioration Glossary Demo (Keras 3 + Streamlit + SHAP)

import os
import numpy as np
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt
import cv2
import shap

# Use standalone Keras 3; TensorFlow is used when gradients are needed
import keras
import tensorflow as tf
from keras.preprocessing import image as keras_image


# -------------------------------
# Basic Streamlit configuration
# -------------------------------
st.set_page_config(page_title="Wood Deterioration Glossary Demo", layout="centered")
st.title("Wood Deterioration Glossary Demo")
st.caption("Upload an image to classify and explore explanations.")

# Model path (relative to this file)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    CURRENT_DIR,
    "model",
    "wood_deterioration_classifier_converted.keras"
)

# ✅ Class labels (must match training labels/order)
CLASS_LABELS = [
    "Biological Growth",
    "Insect Damage",
    "Insufficient Structure",
    "Moisture Damage",
    "Weather",
]

# Glossary descriptions (can be edited/extended)
GLOSSARY = {
    "Biological Growth": "Biological Growth on wood is a general term that can be used when there is evidence of micro-organism infiltration on wooded members, but the specific organism is not yet identified. The growth is of living organisms, such as algae, fungal rot, mildew, mosses, vines and other types of plants on or penetrating wood surfaces. It is best to identify specific organisms which can then assist with a repair or removal plan for the organism. Some molds, such as black mold, are toxic and need special handling during removal. Generally moisture sources must be controlled as well through proper maintenance.",
    "Insect Damage": "There are many types of insect damage and several will be discussed – carpenter ants, carpenter bees, termites and wood borers. Evidence is often seen in the “frass” or fresh wood dust left behind or in holes of various sizes. In all cases, the insects need to be removed (sometimes through extermination) and the damaged wood replaced or residual holes filled. One unsuspected insect damage that is often run into is honeybees forming hives within buildings. These generally do not cause structural damage, but depending on the size of the hive and how to get access to the hives to remove them, siding often has to be removed. For most destructive insects, the buzzing or swarming of the insects seasonally is evidence along with, for termites, generally mud trails. See each entry for insect damage and use this classification if it is too early to determine the exact specie causing the damage. See CA, CB, TE, WB.",
    "Insufficient Structure": "Insufficient structure - IS- is a general term that might be appropriate if there is evidence of obvious shortcomings such as too long a span and failure to properly support floors above or there are cracks which need further analysis. Notation may be made if structural members, such as joists and beams, seem too far apart or they span too long a distance, or that the size of the member is too small to carry the load. Also, the cutting or notching of elements can reduce their bearing capacity. Bouncy floors are one way of testing that there is insufficient structure to meet loading criteria. Also support posts and studs set too far apart or too small in section may seem to have weak lateral support when pushed .The use or crack monitors is helpful to indicate if insufficient structural conditions are stable or not. In surveying a property, it may be sufficient to make a notation of IS for insufficient structure or to use the following notation and reference to each entry; Missing Structure -MS, or Undersized Members for code compliance -UM",
    "Moisture Damage": "Excessive moisture penetration in a building will result in multiple types of damage, often first seen as dark stains on exposed members. Wood in excess of 20% moisture in the member will attract mold, mildew, rot along with insects such as termites and carpenter ants. Leaking gutters, deteriorated roofs, missing siding are all areas where rain, snow or wind driven moisture allow moisture entry. Members need to be assessed as to their structural properties to determine if replacement is needed. Prior to replacing members, the frame should be made weather tight. Excessive humidity in buildings can also result in condensation on sound members eventually leading to various forms of deterioration. See also, Dry Rot (DR), Wet Rot (WR), Punky Wood (PU)",
    "Weather": "Weathered is a general term used to define the slow degradation of wooden materials exposed to outdoor environments and is often seen on exposed areas such as siding, decks, roofs and porches. Weathering can be caused by wind-driven rain, sunlight, heat, cold, sand or dust abrasion which may have removed a protective coating. In some cases, sanding and refinishing protective coatings can save the element."
}
GLOSSARY_LINKS = {
    "Biological Growth": "https://example.com/biological-growth",
    "Insect Damage": "https://example.com/insect-damage",
    "Insufficient Structure": "https://example.com/insufficient-structure",
    "Moisture Damage": "https://example.com/moisture-damage",
    "Weather": "https://example.com/weather",
}


# -------------------------------
# Load model (Keras 3)
# -------------------------------
@st.cache_resource(show_spinner=True)
def load_model_once(path: str):
    m = keras.models.load_model(path, compile=False)
    # For more stable explanations: temporarily set the last layer activation to linear
    try:
        if hasattr(m.layers[-1], "activation"):
            m.layers[-1].activation = tf.keras.activations.linear
    except Exception:
        pass
    return m

try:
    model = load_model_once(MODEL_PATH)
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"❌ Failed to load model from:\n{MODEL_PATH}\n\n{e}")
    st.stop()


# -------------------------------
# Utility functions
# -------------------------------
def preprocess_pil(pil_img, size):
    """Resize + normalize to [0,1], return (1, H, W, 3) and resized PIL image."""
    img = pil_img.resize(size)
    arr = keras_image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0) / 255.0
    return arr.astype("float32"), img

def model_input_hw(model_obj):
    """Infer (H, W, C) from model input shape."""
    in_shape = model_obj.input_shape
    if isinstance(in_shape, list):
        in_shape = in_shape[0]
    _, H, W, C = in_shape
    return int(H), int(W), int(C)

def find_last_conv_layer(m: keras.Model):
    """Search backwards for the last layer with 4D output (N, H, W, C)."""
    for layer in reversed(m.layers):
        try:
            out_shape = getattr(layer, "output_shape", None)
            if out_shape is not None and len(out_shape) == 4:
                return layer.name
        except Exception:
            pass
    return None

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """Compute Grad-CAM heatmap for a given prediction index."""
    conv_layer = model.get_layer(last_conv_layer_name)
    grad_model = tf.keras.models.Model([model.inputs], [conv_layer.output, model.output])
    with tf.GradientTape() as tape:
        conv_outputs, logits = grad_model(img_array, training=False)
        if pred_index is None:
            pred_index = tf.argmax(logits[0])
        target = logits[:, pred_index]
    grads = tape.gradient(target, conv_outputs)          # (N, H, W, C)
    if grads is None or len(grads.shape) != 4:
        raise RuntimeError(f"Invalid grads shape: {None if grads is None else grads.shape}")
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))       # (C,)
    conv_outputs = conv_outputs[0]                       # (H, W, C)
    heatmap = conv_outputs @ pooled[..., tf.newaxis]     # (H, W, 1)
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def smoothgrad_saliency(img_array, model, pred_index=None, n_samples=20, noise_sigma=0.15):
    """SmoothGrad saliency for models without convolutional layers (e.g., MLP)."""
    img = tf.convert_to_tensor(img_array, dtype=tf.float32)  # (1, H, W, 3)
    grads_accum = 0.0
    for _ in range(n_samples):
        noise = tf.random.normal(shape=tf.shape(img), mean=0.0, stddev=noise_sigma)
        x_noisy = tf.clip_by_value(img + noise, 0.0, 1.0)
        with tf.GradientTape() as tape:
            tape.watch(x_noisy)
            logits = model(x_noisy, training=False)
            if pred_index is None:
                pred_index = tf.argmax(logits[0])
            target = logits[:, pred_index]
        grads = tape.gradient(target, x_noisy)  # (1, H, W, 3)
        grads_accum += tf.abs(grads)
    sal = grads_accum / float(n_samples)        # (1, H, W, 3)
    sal = tf.reduce_mean(sal, axis=-1)[0]       # (H, W)
    sal = sal / (tf.reduce_max(sal) + 1e-8)
    return sal.numpy()


# -------------------------------
# Main interaction:
# upload image → predict + explain
# -------------------------------
uploaded_file = st.file_uploader("Select an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Make image available in a broader scope
    image_pil: Image.Image = Image.open(uploaded_file).convert("RGB")
    st.image(image_pil, caption="Uploaded Image", use_container_width=True)

    # Get model input size
    H, W, C = model_input_hw(model)  # e.g., (224, 224, 3)
    image_array, image_resized = preprocess_pil(image_pil, size=(W, H))

    # ---------------------------
    # Predict: logits → softmax probabilities
    # ---------------------------
    logits = model.predict(image_array, verbose=0)[0]   # (num_classes,)
    probs = tf.nn.softmax(logits).numpy()               # (num_classes,)

    predicted_idx = int(np.argmax(probs))
    predicted_class = CLASS_LABELS[predicted_idx]

    # Classification result (as percentage)
    st.subheader("Classification Result")
    st.write(
        f"**{predicted_class}**  —  confidence: **{probs[predicted_idx] * 100:.1f}%**"
    )

    st.subheader("Wood Deterioration Description")
    st.write(GLOSSARY[predicted_class])
    st.markdown(f"[🔗 Learn More]({GLOSSARY_LINKS[predicted_class]})", unsafe_allow_html=True)

    # Class probability table
    with st.expander("Show class probabilities"):
        for cls, p in zip(CLASS_LABELS, probs):
            st.write(f"- {cls}: **{p * 100:.2f}%**")

    # ---------------------------
    # Grad-CAM / SmoothGrad
    # ---------------------------
    st.subheader("Grad-CAM / SmoothGrad Explanation")
    try:
        last_conv = find_last_conv_layer(model)
        if last_conv:
            heatmap = make_gradcam_heatmap(image_array, model, last_conv, pred_index=predicted_idx)
            heat = cv2.resize(heatmap, (image_resized.width, image_resized.height))
            heat = np.uint8(255 * heat)
            color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
            color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
            overlay = cv2.addWeighted(np.array(image_resized, np.uint8), 0.7, color, 0.3, 0)
            st.image(Image.fromarray(overlay), caption=f"Grad-CAM (layer: {last_conv})", use_container_width=True)
        else:
            sal = smoothgrad_saliency(image_array, model, pred_index=predicted_idx, n_samples=20, noise_sigma=0.15)
            sal = (sal * 255.0).astype(np.uint8)
            sal_color = cv2.applyColorMap(cv2.resize(sal, (image_resized.width, image_resized.height)), cv2.COLORMAP_JET)
            sal_color = cv2.cvtColor(sal_color, cv2.COLOR_BGR2RGB)
            overlay = cv2.addWeighted(np.array(image_resized, np.uint8), 0.6, sal_color, 0.4, 0)
            st.image(Image.fromarray(overlay), caption="SmoothGrad (no conv layers found)", use_container_width=True)
    except Exception as e:
        st.error(f"Grad-CAM/SmoothGrad failed: {e}")

    st.info("Highlighted areas show model attention; they may not perfectly match expert-defined deterioration zones.")

    # ---------------------------
    # SHAP explanation (per-class pixel contributions)
    # ---------------------------
    st.subheader("SHAP Explanation (Pixel Contributions)")
    try:
        # Construct an input sample consistent with the model input
        img_for_shap = np.array(image_pil.resize((W, H)), dtype=np.float32) / 255.0
        x_batch = img_for_shap[np.newaxis, ...]  # (1, H, W, C)

        # Prediction function (returns logits, consistent with training)
        def predict_fn(xs):
            xs = np.asarray(xs, dtype=np.float32)
            if xs.ndim == 4 and (xs.shape[1] != H or xs.shape[2] != W):
                xs = tf.image.resize(xs, (H, W)).numpy().astype(np.float32)
            return model.predict(xs, verbose=0)

        masker = shap.maskers.Image("blur(64,64)", (H, W, C))
        explainer = shap.Explainer(predict_fn, masker)
        shap_values = explainer(x_batch, max_evals=400, batch_size=16)

        # Let SHAP draw into the current figure, then grab the figure
        import matplotlib
        matplotlib.use("Agg")
        plt.close('all')
        shap.image_plot(shap_values, show=False)

        fig = plt.gcf()
        # Adjust figure size/layout to leave space for colorbar and titles
        fig.set_size_inches(16, 7)
        fig.subplots_adjust(top=0.70, bottom=0.25, hspace=0.5)

        # Add "class name + probability" to each panel and highlight predicted class
        # fig.axes: [0] is original image; following are per-class maps; last one is colorbar
        titles = [f"{cls} ({probs[i] * 100:.1f}%)" for i, cls in enumerate(CLASS_LABELS)]
        for ax, title in zip(fig.axes[1:1 + len(CLASS_LABELS)], titles):
            ax.set_title(title, fontsize=9, pad=12, fontweight='bold')

        # Highlight the predicted class (index +1 because axes[0] is the original image)
        pred_axis_idx = 1 + predicted_idx
        if pred_axis_idx < len(fig.axes):
            fig.axes[pred_axis_idx].set_title(
                f"{CLASS_LABELS[predicted_idx]} ({probs[predicted_idx] * 100:.1f}%)",
                fontsize=9, color="green", fontweight='bold', pad=12
            )

        st.pyplot(fig, clear_figure=True)
        st.markdown("""
**How to read the SHAP map:**
- The leftmost image is the input.
- Each following panel corresponds to one category (title shows *name (probability)*).
- **Red** areas increase the probability for that class; **blue** areas decrease it.
- The green title marks the predicted category.
        """)
    except Exception as e:
        st.warning(f"SHAP explanation not available: {e}")

else:
    st.info("Upload a JPG/PNG image to start.")


# Example local run (from the project root):
#   conda activate your_env_name
#   streamlit run app.py
