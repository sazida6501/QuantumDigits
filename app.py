"""QuantumDigits — Streamlit Web Application for Hybrid Quantum-Classical Digit Recognition."""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    import streamlit.elements.image as _st_image
    if not hasattr(_st_image, "image_to_url"):
        from streamlit.elements.lib.image_utils import image_to_url as _image_to_url
        _st_image.image_to_url = _image_to_url
except Exception:
    pass

try:
    from streamlit_drawable_canvas import st_canvas
except ImportError:
    st_canvas = None

ARTIFACTS_DIR = Path(__file__).resolve().parent / "saved_artifacts"

MODEL_SPECS = {
    "4-Qubit Hybrid Model": {
        "kind": "quantum",
        "n_qubits": 4,
        "n_layers": 2,
        "weights": "hybrid_4qubit_mnist.pt",
        "pca": "pca_4.joblib",
        "scaler": "scaler_4.joblib",
        "config": "config_4qubit.json",
        "description": "4 PCA features → 4-qubit VQC (2 layers, RY/RZ + CNOT ring) → Classical linear head",
    },
    "8-Qubit Hybrid Model": {
        "kind": "quantum",
        "n_qubits": 8,
        "n_layers": 2,
        "weights": "hybrid_8qubit_mnist.pt",
        "pca": "pca_8.joblib",
        "scaler": "scaler_8.joblib",
        "config": "config_8qubit.json",
        "description": "8 PCA features → 8-qubit VQC (2 layers, RY/RZ + CNOT ring) → Classical linear head",
    },
    "Classical 4D MLP": {
        "kind": "classical",
        "n_qubits": 4,
        "n_layers": None,
        "weights": "classical_4d_mnist.pt",
        "pca": "pca_4.joblib",
        "scaler": "scaler_4.joblib",
        "config": "config_4qubit.json",
        "description": "4 PCA features → Purely classical 3-layer MLP baseline (4 → 16 → 16 → 10)",
    },
}

BENCHMARK_RESULTS = [
    {"Model": "4-Qubit", "Accuracy": "55.40%", "Accuracy (%)": 55.40, "Weighted F1": 0.5421, "Train Time (s)": 39.70},
    {"Model": "8-Qubit", "Accuracy": "77.80%", "Accuracy (%)": 77.80, "Weighted F1": 0.7768, "Train Time (s)": 55.10},
    {"Model": "Classical MLP", "Accuracy": "58.00%", "Accuracy (%)": 58.00, "Weighted F1": 0.5540, "Train Time (s)": 1.43},
]


def build_vqc(n_qubits: int, n_layers: int):
    """Construct a PennyLane QNode matching the notebook's VQC architecture."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch")
    def quantum_circuit(inputs, weights):
        for i in range(n_qubits):
            qml.RY(inputs[..., i], wires=i)

        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RY(weights[layer, i, 0], wires=i)
                qml.RZ(weights[layer, i, 1], wires=i)
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            qml.CNOT(wires=[n_qubits - 1, 0])

        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return quantum_circuit


class HybridQuantumNet(nn.Module):
    """Hybrid Quantum-Classical Neural Network for 10-class MNIST classification."""

    def __init__(self, qnode, weight_shapes: dict, n_qubits: int, num_classes: int = 10):
        super().__init__()
        self.quantum_layer = qml.qnn.TorchLayer(qnode, weight_shapes)
        self.classifier = nn.Sequential(
            nn.Linear(n_qubits, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q_out = self.quantum_layer(x).float()
        return self.classifier(q_out)


class ClassicalBaselineNet(nn.Module):
    """Purely classical MLP taking 4 scaled PCA features as input."""

    def __init__(self, input_dim: int = 4, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_config(config_path: Path, default_qubits: int, default_layers: int | None) -> tuple[int, int | None]:
    """Read n_qubits and n_layers from JSON config when available."""
    if not config_path.exists():
        return default_qubits, default_layers
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return int(cfg.get("n_qubits", default_qubits)), cfg.get("n_layers", default_layers)


def resolve_model_key(model_key: str) -> str:
    """Normalize legacy model key aliases to current MODEL_SPECS keys."""
    if model_key == "Classical MLP Model":
        return "Classical 4D MLP"
    return model_key


@st.cache_resource(show_spinner="Loading trained model and preprocessors...")
def load_model_bundle(model_key: str) -> dict:
    """Load trained PyTorch model, fitted PCA, and MinMaxScaler from saved_artifacts/."""
    model_key = resolve_model_key(model_key)
    spec = MODEL_SPECS[model_key]
    weights_path = ARTIFACTS_DIR / spec["weights"]
    pca_path = ARTIFACTS_DIR / spec["pca"]
    scaler_path = ARTIFACTS_DIR / spec["scaler"]
    config_path = ARTIFACTS_DIR / spec["config"]

    missing = [p.name for p in (weights_path, pca_path, scaler_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing artifact file(s) in {ARTIFACTS_DIR}: {', '.join(missing)}")

    n_qubits, n_layers = load_config(config_path, spec["n_qubits"], spec["n_layers"])
    pca = joblib.load(pca_path)
    scaler = joblib.load(scaler_path)

    device = torch.device("cpu")
    if spec["kind"] == "quantum":
        qnode = build_vqc(n_qubits=n_qubits, n_layers=int(n_layers or 2))
        weight_shapes = {"weights": (int(n_layers or 2), n_qubits, 2)}
        model = HybridQuantumNet(qnode=qnode, weight_shapes=weight_shapes, n_qubits=n_qubits, num_classes=10).to(device)
    else:
        model = ClassicalBaselineNet(input_dim=n_qubits, num_classes=10).to(device)

    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    return {"model": model, "pca": pca, "scaler": scaler, "n_qubits": n_qubits}


def preprocess_canvas_image(rgba_data: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract canvas drawing, crop borders with square MNIST-style padding, and resize to 28x28."""
    if rgba_data is None or rgba_data.size == 0:
        return None

    gray_img = Image.fromarray(rgba_data.astype(np.uint8)).convert("L")
    gray_arr = np.asarray(gray_img, dtype=np.uint8)

    # Detect foreground pixels; return None if canvas is effectively blank
    ys, xs = np.where(gray_arr > 15)
    if ys.size == 0 or xs.size == 0:
        return None

    # Crop tight bounding box around the drawn digit
    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    x_min, x_max = int(xs.min()), int(xs.max()) + 1
    cropped = gray_img.crop((x_min, y_min, x_max, y_max))

    # Pad to a square with ~20% margin so aspect ratio is preserved (like MNIST 20x20 in 28x28)
    w, h = cropped.size
    side = int(max(w, h) * 1.4)
    padded = Image.new("L", (side, side), color=0)
    padded.paste(cropped, ((side - w) // 2, (side - h) // 2))

    resized = padded.resize((28, 28), Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    flat_784 = arr.reshape(1, 28 * 28).astype(np.float32)
    return arr, flat_784


def preprocess_image(image: Image.Image, invert: bool) -> tuple[np.ndarray, np.ndarray]:
    """Convert uploaded image to 28x28 normalized grayscale and flattened (1, 784) float32 vector."""
    gray = ImageOps.exif_transpose(image).convert("L")
    resized = gray.resize((28, 28), Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    if invert:
        arr = 1.0 - arr
    flat_784 = arr.reshape(1, 28 * 28).astype(np.float32)
    return arr, flat_784


def predict_digit(model_key: str, flat_784: np.ndarray) -> tuple[int, np.ndarray]:
    """Run PCA, MinMaxScaler, and model forward pass to return predicted digit and softmax scores."""
    bundle = load_model_bundle(model_key)
    pca_features = bundle["pca"].transform(flat_784)
    scaled_features = bundle["scaler"].transform(pca_features).astype(np.float32)

    if scaled_features.shape != (1, bundle["n_qubits"]):
        raise ValueError(f"Expected feature shape (1, {bundle['n_qubits']}), got {scaled_features.shape}")

    with torch.no_grad():
        logits = bundle["model"](torch.tensor(scaled_features, dtype=torch.float32))
        scores = torch.softmax(logits, dim=1).squeeze(0).numpy()

    predicted_digit = int(np.argmax(scores))
    return predicted_digit, scores


def check_artifacts_status() -> tuple[bool, list[str]]:
    """Verify all 9 expected artifacts exist in saved_artifacts/."""
    expected = [
        "classical_4d_mnist.pt",
        "config_4qubit.json",
        "config_8qubit.json",
        "hybrid_4qubit_mnist.pt",
        "hybrid_8qubit_mnist.pt",
        "pca_4.joblib",
        "pca_8.joblib",
        "scaler_4.joblib",
        "scaler_8.joblib",
    ]
    missing = [name for name in expected if not (ARTIFACTS_DIR / name).exists()]
    return len(missing) == 0, missing


def render_home():
    st.title("⚛️ QuantumDigits")
    st.subheader("Quantum Handwritten Digit Recognition Using Qubits")
    st.markdown(
        """
        **QuantumDigits** is a **Hybrid Quantum-Classical Machine Learning** application built with
        **PennyLane**, **PyTorch**, and **scikit-learn** to classify handwritten digits (`0`–`9`)
        from the **MNIST** dataset.
        """
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**4-Qubit Hybrid Accuracy**\n\n### 55.40%\nWeighted F1: `0.5421`")
    with col2:
        st.success("**8-Qubit Hybrid Accuracy**\n\n### 77.80%\nWeighted F1: `0.7768`")
    with col3:
        st.info("**Classical 4D MLP**\n\n### 58.00%\nWeighted F1: `0.5540`")

    st.divider()
    st.markdown("### How the Hybrid Pipeline Works")
    st.markdown(
        """
        1. **Image Preprocessing:** A `28 × 28` grayscale digit is normalized to `[0.0, 1.0]` and flattened into `784` features.
        2. **PCA Compression:** Principal Component Analysis reduces `784` pixels to `4` or `8` features so they fit on near-term qubit simulators.
        3. **Quantum Angle Encoding:** `MinMaxScaler` maps PCA features into `[0, π]`, encoding each feature onto a qubit with an `RY` rotation gate.
        4. **Variational Quantum Circuit (VQC):** `2` trainable layers of `RY`/`RZ` rotations and `CNOT` ring entanglement process the quantum state.
        5. **Classical Output Head:** `Pauli-Z` expectation values are passed into a PyTorch `nn.Linear` classifier to predict digits `0`–`9`.
        """
    )
    st.info("Use the sidebar to switch between **Digit Prediction**, **Model Comparison**, and **About Project**.")


def _display_prediction_results(model_key: str, flat_784: np.ndarray, processed_28x28: np.ndarray) -> None:
    """Run inference and render the processed 28x28 image, predicted digit, and softmax scores."""
    col_prep, col_res = st.columns([1, 1.5])
    with col_prep:
        st.markdown("**Processed (28×28 MNIST Format)**")
        st.image(processed_28x28, clamp=True)

    with col_res:
        try:
            pred_digit, scores = predict_digit(model_key, flat_784)
        except FileNotFoundError as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            st.error(f"Inference failed: {exc}")
            return

        top_score = float(scores[pred_digit]) * 100.0
        st.markdown("**Prediction Result**")
        st.success(f"### Predicted Digit: **{pred_digit}**")
        st.info(f"**Top Softmax Model Score (uncalibrated):** `{top_score:.2f}%`")
        st.caption(
            "Note: Model scores are uncalibrated `softmax` outputs over logits, not calibrated probabilities."
        )

    st.markdown("### Class Softmax Model Scores (0–9, Uncalibrated)")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    digits = [str(d) for d in range(10)]
    colors = ["#1f77b4" if d != pred_digit else "#2ca02c" for d in range(10)]
    ax.bar(digits, scores * 100.0, color=colors)
    ax.set_xlabel("Digit Class")
    ax.set_ylabel("Softmax Score (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_prediction():
    st.title("✍️ Digit Prediction")
    st.write("Draw a digit (`0`–`9`) or upload an image to run inference using the pre-trained models in `saved_artifacts/`.")

    model_key = st.selectbox("Select Model", list(MODEL_SPECS.keys()), index=1)
    st.caption(MODEL_SPECS[model_key]["description"])

    input_mode = st.radio(
        "Input Method",
        ["Draw Digit (Canvas)", "Upload Image"],
        horizontal=True,
    )

    if input_mode == "Draw Digit (Canvas)":
        if st_canvas is None:
            st.error("`streamlit-drawable-canvas` is not installed. Run `pip install streamlit-drawable-canvas`.")
            return

        if "canvas_key" not in st.session_state:
            st.session_state["canvas_key"] = 0

        col_canvas, col_controls = st.columns([1.1, 1])
        with col_canvas:
            canvas_result = st_canvas(
                fill_color="rgba(255, 255, 255, 0.0)",
                stroke_width=18,
                stroke_color="#FFFFFF",
                background_color="#000000",
                height=280,
                width=280,
                drawing_mode="freedraw",
                key=f"digit_canvas_{st.session_state['canvas_key']}",
            )

        with col_controls:
            st.markdown("**Canvas Controls**")
            st.caption("Draw a single digit (`0`–`9`) in white on the black 280×280 canvas.")
            predict_clicked = st.button("Predict Digit", type="primary")
            clear_clicked = st.button("Clear Canvas")

        if clear_clicked:
            st.session_state["canvas_key"] += 1
            st.rerun()

        if predict_clicked:
            if canvas_result is None or canvas_result.image_data is None:
                st.warning("Canvas is empty. Please draw a digit before clicking Predict Digit.")
                return

            preprocessed = preprocess_canvas_image(canvas_result.image_data)
            if preprocessed is None:
                st.warning("Canvas is empty. Please draw a digit (0–9) before clicking Predict Digit.")
                return

            img_28x28, flat_784 = preprocessed
            _display_prediction_results(model_key, flat_784, img_28x28)
        return

    uploaded_file = st.file_uploader(
        "Upload a handwritten digit image (PNG, JPG, JPEG, BMP, WEBP)",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
    )

    if uploaded_file is None:
        st.info("Upload an image above to see preprocessing and live model prediction.")
        return

    try:
        raw_image = Image.open(uploaded_file)
        raw_image.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        st.error(f"Could not read the uploaded file as a valid image: {exc}")
        return

    # Suggest inversion automatically if background appears light (mean intensity > 0.5)
    preview_gray = np.asarray(ImageOps.exif_transpose(raw_image).convert("L").resize((28, 28)), dtype=np.float32) / 255.0
    default_invert = bool(preview_gray.mean() > 0.5)
    invert_colors = st.checkbox(
        "Invert image colors (recommended for dark digits on a white background)",
        value=default_invert,
        help="MNIST digits are white strokes on a black background.",
    )

    img_28x28, flat_784 = preprocess_image(raw_image, invert=invert_colors)
    st.markdown("**Uploaded Image**")
    st.image(raw_image)
    _display_prediction_results(model_key, flat_784, img_28x28)


def render_comparison():
    st.title("📊 Model Comparison")
    st.write(
        "Verified evaluation results from `QuantumDigits_Final.ipynb` and `PROJECT_REPORT.md` "
        "on the stratified MNIST test set (`2,000` train / `500` test, `seed = 42`, `15` epochs)."
    )

    df = pd.DataFrame(BENCHMARK_RESULTS)
    st.table(df[["Model", "Accuracy", "Weighted F1", "Train Time (s)"]])

    col1, col2 = st.columns(2)
    with col1:
        fig_acc, ax_acc = plt.subplots(figsize=(5, 3.2))
        ax_acc.bar(df["Model"], df["Accuracy (%)"], color=["#1f77b4", "#2ca02c", "#ff7f0e"])
        ax_acc.set_title("Test Accuracy (%)")
        ax_acc.set_ylim(0, 100)
        ax_acc.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_acc)
        plt.close(fig_acc)
    with col2:
        fig_f1, ax_f1 = plt.subplots(figsize=(5, 3.2))
        ax_f1.bar(df["Model"], df["Weighted F1"], color=["#1f77b4", "#2ca02c", "#ff7f0e"])
        ax_f1.set_title("Weighted F1-Score")
        ax_f1.set_ylim(0, 1.0)
        ax_f1.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig_f1)
        plt.close(fig_f1)

    st.success(
        "**Key Finding:** Increasing from **4 qubits** (`28.64%` PCA variance) to **8 qubits** (`44.18%` PCA variance) "
        "improved test accuracy by **+22.40 percentage points** (`55.40% → 77.80%`) and weighted F1 by **+0.2347** (`0.5421 → 0.7768`)."
    )


def render_about():
    st.title("ℹ️ About QuantumDigits")
    st.markdown(
        """
        ### Architecture & Quantum Concepts
        - **MNIST Dataset:** `28 × 28` grayscale handwritten digits (`0`–`9`), loaded via `torchvision.datasets.MNIST` with a stratified `2,000` train / `500` test subset (`seed = 42`).
        - **PCA Dimensionality Reduction:** Compresses `784` pixel intensities into `4` (`pca_4.joblib`) or `8` (`pca_8.joblib`) principal components, fit strictly on training data to prevent leakage.
        - **Quantum Angle Encoding:** `MinMaxScaler` (`scaler_4.joblib` / `scaler_8.joblib`) scales PCA components to `[0, π]`, encoding each feature into qubit $i$ via `qml.RY(x_i, wires=i)`.
        - **Trainable `RY` and `RZ` Gates:** `2` variational layers apply parameterized `RY` and `RZ` single-qubit rotations optimized jointly with classical weights.
        - **`CNOT` Entanglement:** Ring-topology `CNOT` gates entangle neighboring qubits (`0→1→…→n-1→0`) so the circuit captures feature correlations.
        - **Pauli-Z Expectation Values:** Measuring `qml.expval(qml.PauliZ(i))` yields $n$ real values in `[-1, 1]`.
        - **Classical Output Layer:** A PyTorch `nn.Sequential` head (`nn.Linear(n_qubits, 16) → ReLU → nn.Linear(16, 10)`) maps quantum expectation values to `10` digit logits.
        """
    )


def main():
    st.set_page_config(
        page_title="QuantumDigits — Quantum Handwritten Digit Recognition",
        page_icon="⚛️",
        layout="wide",
    )

    with st.sidebar:
        st.title("⚛️ QuantumDigits")
        page = st.radio(
            "Navigation",
            ["Home", "Digit Prediction", "Model Comparison", "About Project"],
        )
        st.divider()
        all_ok, missing = check_artifacts_status()
        if all_ok:
            st.success("All 9 artifacts loaded from `saved_artifacts/`")
        else:
            st.warning(f"Missing artifacts: {', '.join(missing)}")

    if page == "Home":
        render_home()
    elif page == "Digit Prediction":
        render_prediction()
    elif page == "Model Comparison":
        render_comparison()
    else:
        render_about()


if __name__ == "__main__":
    main()
