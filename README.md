# QuantumDigits — Quantum Handwritten Digit Recognition Using Qubits

A **Hybrid Quantum-Classical Neural Network** project built with **PennyLane** and **PyTorch** in **Google Colab** to classify handwritten digits (`0`–`9`) from the **MNIST** dataset.

---

## 1. Project Objective & Problem Statement

Handwritten digit recognition is a classic multi-class computer vision task (`10` classes: `0`–`9`). Because near-term quantum simulators and NISQ devices can only process a limited number of qubits efficiently, encoding all `784` raw pixels (`28 × 28`) directly is impractical.

This project investigates how **Principal Component Analysis (PCA)** can compress MNIST images into `4` and `8` features, encode them into quantum states using **Variational Quantum Circuits (VQCs)**, and train a **Hybrid Quantum-Classical Neural Network** end-to-end with PyTorch—while comparing performance against a classical neural network baseline.

---

## 2. Dataset

- **Dataset**: MNIST Handwritten Digits (`28 × 28` grayscale images, `10` classes `0`–`9`).
- **Preprocessing**:
  1. Normalize pixel intensities from `[0, 255]` to `[0.0, 1.0]`.
  2. Flatten each `28 × 28` image into a `784`-dimensional feature vector.
  3. Create a balanced subset (`2,000` training / `500` test images, `seed = 42` as recorded in `config_4qubit.json` and `config_8qubit.json`) for fast execution on Google Colab CPU.
  4. Apply **PCA** (fit on training data only) to reduce `784` features to `4` features (or `8` features).
  5. Scale PCA outputs to `[0, π]` using `MinMaxScaler` so they map cleanly to `RY` rotation angles.

---

## 3. Technologies & Libraries Used

- **Google Colab** (Python 3, CPU runtime)
- **PennyLane** (`0.45.1` in Colab) — quantum circuit simulation (`default.qubit`) and `qml.qnn.TorchLayer`
- **PyTorch & Torchvision** — hybrid neural network, `torchvision.datasets.MNIST` dataset loading, `CrossEntropyLoss`, `Adam` optimizer, classical baseline
- **Scikit-learn** — `PCA`, `MinMaxScaler`, accuracy, precision, recall, F1-score, confusion matrix
- **NumPy & pandas** — numerical arrays and comparison tables
- **Matplotlib & Seaborn** — digit grids, circuit diagrams, training curves, confusion matrices
- **Joblib** — serialization of fitted `PCA` and `MinMaxScaler` objects

---

## 4. Quantum Circuit & Hybrid Model Architecture

### 4.1 4-Qubit & 8-Qubit Variational Quantum Circuits
1. **Angle Encoding**: Each scaled PCA feature `x_i ∈ [0, π]` is encoded into qubit `i` via an `RY(x_i)` rotation gate (`4` qubits or `8` qubits).
2. **Trainable Variational Layers (`n_layers = 2`)**:
   - Parameterized single-qubit rotation gates (`RY`, `RZ` / `RY`).
   - `CNOT` entanglement gates connecting neighboring qubits.
3. **Measurement**: `n` **Pauli-Z expectation values** `⟨Z_i⟩ ∈ [-1, 1]`.

### 4.2 Hybrid Quantum-Classical Model
The PennyLane `QNode` is wrapped with `qml.qnn.TorchLayer` and connected to a classical PyTorch classification head (`nn.Linear`) that outputs `10` logits corresponding to digits `0`–`9`. Gradients flow end-to-end through both classical weights and quantum circuit parameters.

### 4.3 Classical Neural Network Comparison
A purely classical Multi-Layer Perceptron (`classical_4d_mnist.pt`) is trained on the same `4`-dimensional PCA features to provide a classical reference point.

---

## 5. Actual Experimental Results

| Model | Qubits / Input Dim | Test Accuracy | F1-Score | Saved Weights |
| :--- | :---: | :---: | :---: | :--- |
| **Hybrid 4-Qubit Model** | `4` qubits (`4` PCA) | **55.40%** | **0.5421** | `saved_artifacts/hybrid_4qubit_mnist.pt` |
| **Hybrid 8-Qubit Model** | `8` qubits (`8` PCA) | **77.80%** | **0.7768** | `saved_artifacts/hybrid_8qubit_mnist.pt` |
| **Classical Neural Network** | `4` PCA features | *Baseline saved* | — | `saved_artifacts/classical_4d_mnist.pt` |

> **Key Finding**: Increasing from `4` qubits (`4` PCA features) to `8` qubits (`8` PCA features) improved test accuracy by **+22.40 percentage points** (`55.40% → 77.80%`) and F1-score by **+0.2347** (`0.5421 → 0.7768`), because 8 PCA components retain substantially more discriminative information from the `784` MNIST pixels.

---

## 6. Project Structure

```text
QuantumDigits/
├── QuantumDigits_Final.ipynb
├── README.md
├── PROJECT_REPORT.md
├── requirements.txt
├── saved_artifacts/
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

## 7. How to Run in Google Colab

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `QuantumDigits_Final.ipynb` (**File → Upload notebook**).
3. Keep the default **CPU** runtime (**Runtime → Change runtime type → CPU**).
4. Run **Runtime → Run all** (the first cell installs PennyLane and required packages).
5. To reload saved models locally or in Colab, load `pca_*.joblib`, `scaler_*.joblib`, and `*.pt` from `saved_artifacts/`.

---

## 8. Limitations & Future Improvements

- **PCA Information Loss**: Compressing `784` pixels to `4` or `8` dimensions discards fine spatial edges, limiting accuracy on visually similar digits (e.g., `4` vs `9`).
- **Subset Size & Simulation Cost**: Classical statevector simulation scales as `O(2^n)`, so a `2,000`-sample subset was used for fast Colab execution.
- **Future Work**: Test `12`–`16` qubits (or convolutional classical feature extractors / amplitude encoding), tune learning-rate schedules, and benchmark on real quantum hardware via Qiskit/PennyLane plugins.
