# QuantumDigits — Quantum Handwritten Digit Recognition Using Qubits

[![Notebook](https://img.shields.io/badge/Notebook-QuantumDigits__Final.ipynb-F37626?logo=jupyter&logoColor=white)](https://github.com/sazida6501/QuantumDigits/blob/main/QuantumDigits_Final.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sazida6501/QuantumDigits/blob/main/QuantumDigits_Final.ipynb)
[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.45.1-19B5FE)](https://pennylane.ai/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Hybrid%20QNN-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

A **Hybrid Quantum-Classical Neural Network** for 10-class handwritten digit recognition (`0`–`9`) on the **MNIST** dataset, built with **PennyLane**, **PyTorch**, and **scikit-learn** in **Google Colab**.

> **Final Executed Notebook:** [QuantumDigits_Final.ipynb](https://github.com/sazida6501/QuantumDigits/blob/main/QuantumDigits_Final.ipynb)

---

## 1. Project Objective & Problem Statement

Handwritten digit recognition is a foundational multi-class classification problem (`10` classes: `0`–`9`). Each MNIST image contains `784` pixels (`28 × 28`), which cannot be encoded directly one-pixel-per-qubit on near-term quantum hardware or classical statevector simulators (where memory scales as $O(2^n)$ for $n$ qubits).

**QuantumDigits** addresses this bottleneck by:
1. Compressing `784`-dimensional MNIST images into `4` or `8` principal components using **Principal Component Analysis (PCA)**.
2. Encoding the compressed features into quantum states via **angle encoding** on a **Variational Quantum Circuit (VQC)**.
3. Training an end-to-end **Hybrid Quantum-Classical Neural Network** in PyTorch and evaluating how scaling from **4 qubits** to **8 qubits** impacts classification accuracy and F1-score, alongside a classical MLP baseline.

---

## 2. Technologies Used

| Category | Tools & Libraries | Role in Project |
| :--- | :--- | :--- |
| **Language & Runtime** | Python 3, Google Colab (CPU) | Interactive training, evaluation, and reproducibility |
| **Quantum Computing** | PennyLane (`0.45.1`) | `default.qubit` simulator, VQC definition, `qml.qnn.TorchLayer` |
| **Deep Learning & Data** | PyTorch, Torchvision | Hybrid QNN, `CrossEntropyLoss`, `Adam` optimizer, `torchvision.datasets.MNIST` |
| **ML & Preprocessing** | scikit-learn, NumPy, pandas | `PCA`, `MinMaxScaler`, `StratifiedShuffleSplit`, accuracy/F1 metrics |
| **Serialization & Plots** | Joblib, Matplotlib, Seaborn | Saving preprocessors (`*.joblib`), digit grids, circuit & confusion matrix plots |

---

## 3. Hybrid Quantum-Classical Architecture

The model combines classical dimensionality reduction, a parameterized quantum circuit, and a classical linear classification head trained jointly with backpropagation.

```mermaid
flowchart LR
    A["MNIST Dataset (28x28 Grayscale)"] --> B["Preprocessing (Normalize, Flatten 784-D)"]
    B --> C["PCA Reduction (4-D or 8-D)"]
    C --> D["Angle Encoding (MinMaxScaler to 0..pi + RY)"]
    D --> E["Variational Quantum Circuit (2 Layers, CNOT Ring, Pauli-Z)"]
    E --> F["Classical Neural Network (nn.Linear to 10 Logits)"]
    F --> G["Digit Prediction (0-9)"]
```

### How It Works
1. **Preprocessing:** Pixel intensities are normalized from `[0, 255]` to `[0.0, 1.0]` and flattened to `784` features. A stratified subset of `2,000` training and `500` test images (`seed = 42`) is created.
2. **PCA Compression:** `PCA(n_components=4)` or `PCA(n_components=8)` is fit **only** on the training split to prevent data leakage.
3. **Angle Encoding:** `MinMaxScaler(feature_range=(0, π))` maps each PCA feature $x_i \in [0, \pi]$ to an `RY(x_i)` rotation gate on qubit $i$.
4. **Variational Quantum Circuit (VQC):** `n_layers = 2` trainable layers of parameterized `RY` and `RZ` rotations followed by `CNOT` ring entanglement, measured via `PauliZ` expectation values $\langle Z_i \rangle \in [-1, 1]$.
5. **Classical Classification Head:** The PennyLane `QNode` is wrapped with `qml.qnn.TorchLayer` and connected to a PyTorch `nn.Linear(n_qubits, 10)` layer outputting class logits for digits `0`–`9`.

---

## 4. 4-Qubit vs. 8-Qubit Experiments

Both experiments share the exact same dataset split (`2,000` train / `500` test, `seed = 42`), circuit depth (`n_layers = 2`), optimizer (`Adam`), and `15` training epochs:

- **4-Qubit Experiment (`N_QUBITS_4 = 4`):** Compresses `784` pixels to `4` PCA components (`28.64%` variance retained) and feeds them into a 4-qubit VQC (`266` total trainable parameters).
- **8-Qubit Experiment (`N_QUBITS_8 = 8`):** Compresses `784` pixels to `8` PCA components (`44.18%` variance retained) and feeds them into an 8-qubit VQC to evaluate whether higher-dimensional quantum feature encoding improves digit separability.
- **Classical Baseline:** A purely classical MLP (`classical_4d_mnist.pt`) trained on the same `4`-dimensional PCA features provides a classical reference under identical preprocessing.

### Actual Reported Evaluation Metrics

| Model | Qubits / Input Dim | Train / Test Samples | Test Accuracy | Weighted F1-Score | Train Time | Saved Weights |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Hybrid 4-Qubit Model** | `4` qubits (`4` PCA) | `2,000` / `500` | **55.40%** | **0.5421** | `39.7s` | `saved_artifacts/hybrid_4qubit_mnist.pt` |
| **Hybrid 8-Qubit Model** | `8` qubits (`8` PCA) | `2,000` / `500` | **77.80%** | **0.7768** | `55.1s` | `saved_artifacts/hybrid_8qubit_mnist.pt` |
| **Classical 4D MLP Baseline** | `4` PCA features | `2,000` / `500` | **58.00%** | **0.5540** | `1.43s` | `saved_artifacts/classical_4d_mnist.pt` |

> **Key Finding:** Scaling from **4 qubits** to **8 qubits** increased test accuracy by **+22.40 percentage points** (`55.40% → 77.80%`) and weighted F1-score by **+0.2347** (`0.5421 → 0.7768`), driven by the higher visual variance preserved by 8 PCA components.

---

## 5. `saved_artifacts/` & Model Files

All trained model weights, fitted preprocessors, and experiment configuration files are stored in [`saved_artifacts/`](./saved_artifacts):

| File | Description |
| :--- | :--- |
| `hybrid_4qubit_mnist.pt` | Trained PyTorch `state_dict` for the 4-qubit hybrid quantum-classical model |
| `hybrid_8qubit_mnist.pt` | Trained PyTorch `state_dict` for the 8-qubit hybrid quantum-classical model |
| `classical_4d_mnist.pt` | Trained PyTorch `state_dict` for the 4-D classical MLP baseline |
| `pca_4.joblib` / `pca_8.joblib` | Fitted scikit-learn `PCA` transformers (`784 → 4` and `784 → 8`) |
| `scaler_4.joblib` / `scaler_8.joblib` | Fitted `MinMaxScaler` objects mapping PCA features to `[0, π]` |
| `config_4qubit.json` / `config_8qubit.json` | Experiment metadata (`n_qubits`, `n_layers`, `train_samples`, `test_samples`, `seed`) |

---

## 6. Streamlit Web Application (`app.py`)

QuantumDigits includes an interactive **Streamlit** web app ([`app.py`](./app.py)) that reuses the pre-trained models, fitted `PCA` transformers, and `MinMaxScaler` objects from `saved_artifacts/`.

### Features
- **Home:** Overview of the hybrid quantum-classical pipeline and verified benchmark metrics.
- **Digit Prediction:** Upload a handwritten digit image (`PNG`/`JPG`), preview the `28 × 28` MNIST-normalized input (with optional color inversion for dark-on-white drawings), select **4-Qubit Hybrid**, **8-Qubit Hybrid**, or **Classical MLP**, and view the predicted digit (`0`–`9`) with uncalibrated softmax model scores.
- **Model Comparison:** Side-by-side table and charts of the verified test accuracy, weighted F1-score, and training times.
- **About Project:** Beginner-friendly walkthrough of MNIST, PCA, angle encoding, `RY`/`RZ` gates, `CNOT` entanglement, `Pauli-Z` measurements, and the classical output head.

### Local Installation & Launch (Windows)
```powershell
pip install -r requirements.txt
streamlit run app.py
```

### Google Colab Execution (via Temporary Tunnel)
1. Open [`QuantumDigits_Colab_Streamlit.ipynb`](https://colab.research.google.com/github/sazida6501/QuantumDigits/blob/main/QuantumDigits_Colab_Streamlit.ipynb) in **Google Colab**.
2. Run **Step 1** and **Step 2** to clone the repository and install `requirements.txt` inside the Colab runtime.
3. Run **Step 3** to verify all 9 files in `saved_artifacts/` and test predictions across all three pre-trained models.
4. Run **Step 4** to start Streamlit on port `8501` and open the secure `localtunnel` URL using the printed Colab public IP as the tunnel password.

---

## 7. How to Open and Run in Google Colab

1. Click the **Open in Colab** badge at the top of this README, or open [Google Colab](https://colab.research.google.com/) and upload [`QuantumDigits_Final.ipynb`](./QuantumDigits_Final.ipynb) (**File → Upload notebook**).
2. Use the standard **CPU** runtime (**Runtime → Change runtime type → CPU**).
3. Run **Runtime → Run all** (the first code cell installs `pennylane`, and `torchvision.datasets.MNIST` downloads MNIST automatically).
4. To run locally instead of Colab, install dependencies from [`requirements.txt`](./requirements.txt):
   ```bash
   pip install -r requirements.txt
   ```

---

## 8. Project Structure

```text
QuantumDigits/
├── app.py                         # Streamlit web application for live digit prediction
├── QuantumDigits_Colab_Streamlit.ipynb  # Google Colab launcher for the Streamlit app
├── QuantumDigits_Final.ipynb      # Final executed notebook (4-qubit & 8-qubit experiments)
├── README.md                      # Project documentation
├── PROJECT_REPORT.md              # Detailed final project report
├── requirements.txt               # Python package dependencies
├── .gitignore                     # Git ignore rules
├── saved_artifacts/               # Trained weights, PCA/scaler objects, and JSON configs
│   ├── classical_4d_mnist.pt
│   ├── config_4qubit.json
│   ├── config_8qubit.json
│   ├── hybrid_4qubit_mnist.pt
│   ├── hybrid_8qubit_mnist.pt
│   ├── pca_4.joblib
│   ├── pca_8.joblib
│   ├── scaler_4.joblib
│   └── scaler_8.joblib
└── results/
```

---

## 9. Limitations & Future Improvements

- **PCA Information Loss:** Linear PCA compression from `784` pixels to `4` or `8` dimensions discards fine spatial edges, making visually similar digits (e.g., `4` vs. `9`) harder to separate.
- **Classical Simulation Scaling:** Statevector simulation scales exponentially as $O(2^n)$, so a `2,000`-sample training subset was used for fast Colab CPU execution.
- **Future Work:**
  - Replace linear PCA with a trainable classical CNN/autoencoder bottleneck before the quantum layer.
  - Explore data re-uploading circuits and alternative entangling topologies.
  - Benchmark on larger subsets using GPU-accelerated simulators (`lightning.gpu`) or real quantum hardware via PennyLane plugins.
