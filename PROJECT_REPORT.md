# Final Project Report: Quantum Handwritten Digit Recognition Using Qubits

**Project Name:** QuantumDigits  
**Notebook:** `QuantumDigits_Final.ipynb`  
**Execution Environment:** Google Colab (Python 3, PennyLane `0.45.1`, PyTorch, Torchvision, Scikit-learn)

---

## 1. Project Objective & Problem Statement

The goal of **QuantumDigits** is to build, train, and evaluate a **Hybrid Quantum-Classical Neural Network** capable of recognizing handwritten digits (`0`–`9`) from the MNIST dataset. Because simulating quantum circuits on classical hardware scales exponentially (`2^n` amplitudes for `n` qubits), high-dimensional `784`-pixel images cannot be directly mapped one-pixel-per-qubit. We address this by combining **PCA dimensionality reduction** with **Variational Quantum Circuits (VQCs)** in PennyLane and a **PyTorch** classification head.

---

## 2. Dataset & Preprocessing Methodology

1. **MNIST Dataset**: `28 × 28` grayscale images of handwritten digits (`0`–`9`), loaded via `torchvision.datasets.MNIST`.
2. **Normalization & Flattening**: Pixel values are scaled from `[0, 255]` to `[0.0, 1.0]` and reshaped to `784` features per image.
3. **Train / Test Split**: As recorded in `saved_artifacts/config_4qubit.json` and `saved_artifacts/config_8qubit.json`, the experiments use `2,000` training samples and `500` test samples with `seed = 42` for reproducibility.
4. **PCA Dimensionality Reduction**:
   - **4-Qubit Experiment**: `PCA(n_components=4)` reduces `784 → 4` features (`saved_artifacts/pca_4.joblib`).
   - **8-Qubit Experiment**: `PCA(n_components=8)` reduces `784 → 8` features (`saved_artifacts/pca_8.joblib`).
   - PCA is fit **only** on training data to prevent data leakage.
5. **Angle Scaling**: `MinMaxScaler(feature_range=(0, π))` (`scaler_4.joblib`, `scaler_8.joblib`) maps PCA features into valid `RY` rotation angles.

---

## 3. Quantum Circuit & Hybrid Model Architecture

### 3.1 Variational Quantum Circuit (4-Qubit & 8-Qubit)
- **Quantum Simulator**: PennyLane `default.qubit` (`4` wires for 4-qubit, `8` wires for 8-qubit).
- **Angle Encoding**: `qml.RY(inputs[i], wires=i)` encodes each scaled PCA feature into a qubit.
- **Variational Ansatz (`n_layers = 2`)**: Two trainable layers of parameterized single-qubit rotations followed by `CNOT` entangling gates.
- **Measurement**: `PauliZ` expectation value `⟨Z_i⟩ ∈ [-1, 1]` measured on every qubit.

### 3.2 Hybrid Quantum-Classical Integration
The QNode is wrapped into PyTorch via `qml.qnn.TorchLayer` and connected to a classical `nn.Linear` head producing `10` class logits. Both quantum circuit weights and classical linear weights are trained jointly using `CrossEntropyLoss` and the `Adam` optimizer.

### 3.3 Classical Neural Network Baseline
A purely classical MLP (`classical_4d_mnist.pt`) taking the same `4` PCA features is included for comparison under the same preprocessing pipeline.

---

## 4. Actual Experimental Results

| Experiment | Qubits / Input Dim | Train / Test Samples | Layers | Test Accuracy | Weighted F1-Score | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **4-Qubit Hybrid Quantum Model** | `4` qubits (`4` PCA) | `2,000` / `500` | `2` | **55.40%** | **0.5421** | `39.7s` |
| **8-Qubit Hybrid Quantum Model** | `8` qubits (`8` PCA) | `2,000` / `500` | `2` | **77.80%** | **0.7768** | `55.1s` |
| **Classical 4D MLP Baseline** | `4` PCA features | `2,000` / `500` | — | **58.00%** | **0.5540** | `1.43s` |

Both the 4-qubit and 8-qubit experiments include `10 × 10` confusion matrix visualizations (`0`–`9`) in `QuantumDigits_Final.ipynb`.

### Analysis of Results
- Scaling from **4 qubits** to **8 qubits** increased test accuracy from **55.40%** to **77.80%** (`+22.40%`) and F1-score from **0.5421** to **0.7768** (`+0.2347`).
- This substantial gain reflects the higher visual variance preserved by `8` PCA components compared to `4`, giving the 8-qubit variational circuit richer features to separate digit classes.
- No quantum superiority over full-pixel classical CNNs is claimed; the comparison demonstrates how qubit count and feature compression govern hybrid VQC accuracy.

---

## 5. Saved Model & Preprocessing Artifacts

All 9 trained model weights, fitted preprocessors, and configuration files are stored in `saved_artifacts/`:
- `hybrid_4qubit_mnist.pt`, `pca_4.joblib`, `scaler_4.joblib`, `config_4qubit.json`
- `hybrid_8qubit_mnist.pt`, `pca_8.joblib`, `scaler_8.joblib`, `config_8qubit.json`
- `classical_4d_mnist.pt`

---

## 6. Limitations & Future Improvements

1. **PCA Compression Bottleneck**: `4` or `8` linear PCA components cannot capture all non-linear stroke patterns in `784` pixels.
2. **Classical Simulation Scaling**: Simulating `8` qubits (`256` amplitudes) is noticeably slower than `4` qubits (`16` amplitudes) on CPU, limiting dataset size to `2,000` training images.
3. **Future Improvements**:
   - Replace PCA with a small trainable classical CNN/autoencoder bottleneck before the quantum layer.
   - Experiment with data re-uploading circuits or hardware-efficient entangling topologies.
   - Train on larger subsets using GPU-accelerated simulators (`lightning.gpu`).

---

## 7. Conclusion

**QuantumDigits** successfully implements, trains, evaluates, and persists both **4-qubit** (`55.40%` accuracy, `0.5421` F1) and **8-qubit** (`77.80%` accuracy, `0.7768` F1) hybrid quantum-classical neural networks on MNIST in Google Colab, complete with a classical baseline and reproducible saved artifacts.
