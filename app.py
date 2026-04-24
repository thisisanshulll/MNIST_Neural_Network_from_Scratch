import streamlit as st
import numpy as np
import cv2
from streamlit_drawable_canvas import st_canvas
from model import MLP
import os

# Set page config
st.set_page_config(page_title="MNIST Handwritten Digit Classifier", layout="centered")

# --- CSS for modern look ---
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #4CAF50;
        color: white;
    }
    .prediction-card {
        padding: 20px;
        background: white;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🔢 MNIST Neural Network from Scratch")
st.write("Draw a digit (0-9) below and let the neural network predict it!")

# --- Load Model ---
WEIGHTS_PATH = "mnist_weights.pkl"

@st.cache_resource
def load_trained_model():
    model = MLP()
    if os.path.exists(WEIGHTS_PATH):
        model.load(WEIGHTS_PATH)
        return model
    return None

model = load_trained_model()

if model is None:
    st.warning("⚠️ Weights file not found. Please run `python train.py` first to train the model!")
    st.stop()


def preprocess_canvas_image(image_rgba):
    """Convert canvas RGBA image to MNIST-like 28x28 normalized vector."""
    img_gray = cv2.cvtColor(image_rgba, cv2.COLOR_RGBA2GRAY)

    # Threshold to isolate bright strokes and remove anti-aliased noise.
    _, binary = cv2.threshold(img_gray, 30, 255, cv2.THRESH_BINARY)

    # If drawing is effectively empty, return None.
    if np.count_nonzero(binary) < 20:
        return None

    ys, xs = np.where(binary > 0)
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    digit = binary[y0 : y1 + 1, x0 : x1 + 1]

    # Fit digit inside a 20x20 box (same convention as classic MNIST preprocessing).
    h, w = digit.shape
    scale = 20.0 / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    digit_resized = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas_28 = np.zeros((28, 28), dtype=np.uint8)
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    canvas_28[y_off : y_off + new_h, x_off : x_off + new_w] = digit_resized

    # Center by center-of-mass to reduce positional bias.
    coords = np.column_stack(np.where(canvas_28 > 0))
    if len(coords) > 0:
        cy, cx = coords.mean(axis=0)
        shift_x = int(round(14 - cx))
        shift_y = int(round(14 - cy))
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        canvas_28 = cv2.warpAffine(canvas_28, M, (28, 28), borderValue=0)

    return (canvas_28.reshape(1, 784) / 255.0).astype(np.float32)

# --- Drawing Canvas ---
st.subheader("Draw Here")
canvas_result = st_canvas(
    fill_color="rgba(255, 255, 255, 1)",
    stroke_width=20,
    stroke_color="#FFFFFF",
    background_color="#000000",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

# --- Prediction Logic ---
if canvas_result.image_data is not None:
    # Get the image data
    img = canvas_result.image_data.astype(np.uint8)

    img_normalized = preprocess_canvas_image(img)
    if img_normalized is not None:
        if st.button("Predict"):
            probs = model.forward(img_normalized)
            prediction = np.argmax(probs)
            confidence = np.max(probs) * 100
            
            # Show Result
            st.markdown(f"""
                <div class="prediction-card">
                    <h3>Prediction</h3>
                    <h1 style='font-size: 80px; color: #4CAF50;'>{prediction}</h1>
                    <p>Confidence: {confidence:.2f}%</p>
                </div>
            """, unsafe_allow_html=True)
            
            # Show probabilities chart
            st.subheader("Probabilities")
            prob_dict = {str(i): float(probs[0][i]) for i in range(10)}
            st.bar_chart(prob_dict)
    else:
        st.info("Draw a digit on the canvas to see the prediction.")

st.sidebar.title("About")
st.sidebar.info("""
This project implements a Multi-Layer Perceptron from scratch using NumPy.
- **Layers**: 784 (Input) -> 128 (ReLU) -> 128 (ReLU) -> 10 (Softmax)
- **Frameworks**: None (Pure NumPy)
- **Training**: Trained on MNIST Dataset
""")
