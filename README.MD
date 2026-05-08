# DeepFake Detection Browser Extension

## Overview

This project is an AI-powered DeepFake Detection system built as a final-semester research project. The system detects whether an uploaded image is REAL or FAKE using deep learning and forensic image analysis techniques.

The project evolved from a standard RGB image classifier into an advanced forensic-aware architecture integrating:

* EfficientNet-B0 transfer learning
* Advanced augmentations
* Fine-tuning strategies
* FFT (Frequency Domain) analysis
* SRM (Spatial Rich Model) residual filters
* Grad-CAM explainability
* Browser extension deployment
* FastAPI backend inference system

---

# Final Project Structure

## Primary Deployment Model

### RGB EfficientNet-B0 Model

This is the main production/deployment model.

### Final Metrics

| Metric    | Value |
| --------- | ----- |
| Accuracy  | 94.6% |
| Precision | 0.946 |
| Recall    | 0.946 |
| F1 Score  | 0.946 |

### Final Confusion Matrix

```text
[[936, 64],
 [44, 956]]
```

### Final Model File

```text
models/deepfake_efficientnet_b0_best.pth
```

---

## Advanced Research Model

### FFT + SRM Forensic Fusion Model

This model extends the RGB pipeline using:

* FFT spectral analysis
* SRM residual filters
* 7-channel forensic feature fusion

### Input Channels

| Channel Type | Count |
| ------------ | ----- |
| RGB          | 3     |
| FFT          | 1     |
| SRM          | 3     |
| Total        | 7     |

### Final Metrics

| Metric    | Value |
| --------- | ----- |
| Accuracy  | 91.3% |
| Precision | 0.914 |
| Recall    | 0.913 |
| F1 Score  | 0.913 |

### Final Confusion Matrix

```text
[[920, 80],
 [93, 907]]
```

### Final Model File

```text
models/deepfake_efficientnet_b0_best_adv.pth
```

---

# Research Motivation

Deepfakes generated using GANs and AI face manipulation techniques often leave:

* spatial inconsistencies
* spectral artifacts
* high-frequency anomalies
* compression traces
* residual forensic patterns

The objective of this project was not only to classify deepfakes, but also to explore whether forensic-domain features improve robustness on unseen internet deepfakes.

---

# Technologies Used

## Frameworks & Libraries

* Python
* PyTorch
* Torchvision
* FastAPI
* NumPy
* PIL
* OpenCV

## Model Architecture

* EfficientNet-B0
* Transfer Learning
* Partial Backbone Fine-Tuning

---

# Dataset Structure

```text
backend/
 ├── dataset/
 │    ├── train/
 │    ├── valid/
 │    └── test/
```

The dataset consists of REAL and FAKE facial images resized to:

```text
256 × 256
```

---

# Training Evolution

## Phase 1 — Baseline RGB Model

Initial model trained using:

* EfficientNet-B0
* RGB images only
* Transfer learning
* Basic augmentations

Initial performance:

```text
~81%
```

---

## Phase 2 — Improved Augmentations

Added:

* JPEG compression simulation
* Gaussian blur
* noise perturbation
* random resized crops
* horizontal flipping
* color jitter

Performance improved significantly.

---

## Phase 3 — Fine-Tuning

Changes:

* unfroze last EfficientNet blocks
* switched to Adam optimizer
* used 256px images
* reduced learning rates gradually
* resumed from best checkpoint

Performance reached:

```text
94.6%
```

---

## Phase 4 — FFT/SRM Forensic Extension

Added:

* FFT branch
* SRM residual filters
* 7-channel feature fusion

Purpose:

* improve forensic awareness
* improve robustness to unseen deepfakes
* analyze frequency-domain artifacts

---

# FFT Pipeline

FFT processing:

```python
fft = torch.fft.fft2(gray)
fft_shift = torch.fft.fftshift(fft)
magnitude = torch.log1p(torch.abs(fft_shift))
```

The FFT branch helps identify abnormal spectral patterns often left by GAN-generated images.

---

# SRM Pipeline

SRM filters are applied to grayscale images to extract residual forensic traces.

Three SRM kernels are used.

The outputs are normalized before concatenation.

Purpose:

* emphasize manipulation traces
* suppress semantic content
* improve forensic signal learning

---

# Advanced Model Architecture

The advanced forensic model uses:

```text
RGB + FFT + SRM → 7-channel input → EfficientNet-B0
```

The first convolution layer was adapted from:

```text
3 channels → 7 channels
```

Additional channels were initialized using averaged pretrained RGB weights.

---

# Explainability — Grad-CAM

Grad-CAM visualization was implemented to show:

* which regions influenced predictions
* forensic attention regions
* manipulated facial areas

This improves:

* interpretability
* explainability
* research value

---

# Training Configuration

## Final RGB Model

| Parameter         | Value             |
| ----------------- | ----------------- |
| Image Size        | 256               |
| Batch Size        | 8                 |
| Learning Rate     | 1e-5              |
| Additional Epochs | 10                |
| Optimizer         | Adam              |
| Scheduler         | ReduceLROnPlateau |

---

## Final FFT/SRM Model

| Parameter      | Value |
| -------------- | ----- |
| Image Size     | 256   |
| Batch Size     | 8     |
| Learning Rate  | 5e-5  |
| Epochs         | 20    |
| Optimizer      | Adam  |
| Input Channels | 7     |

---

# Learning Rate Strategy

The project used progressive LR reduction:

| Stage           | LR   |
| --------------- | ---- |
| Early Training  | 1e-4 |
| Fine-Tuning     | 5e-5 |
| Late Refinement | 1e-5 |

This improved:

* convergence stability
* generalization
* late-stage optimization

---

# Scheduler Used

```python
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=2
)
```

The scheduler helped:

* stabilize late training
* reduce oscillations
* improve final convergence

---

# Browser Extension

The system integrates with a browser extension that:

* uploads images
* sends them to FastAPI backend
* receives prediction results
* displays:

  * REAL / FAKE label
  * confidence score
  * Grad-CAM heatmap

---

# Backend API

Built using FastAPI.

Main endpoint:

```text
POST /predict
```

Returns:

```json
{
  "label": "fake",
  "score": 0.97,
  "heatmap": "base64_string"
}
```

---

# File Structure

```text
DeepFakeDetectionBrowserExtension/
│
├── backend/
│   ├── app.py
│   ├── train.py
│   ├── requirements.txt
│   ├── dataset/
│   └── models/
│
├── extension/
│
└── README.md
```

---

# Key Research Contributions

## 1. Comparative Deepfake Detection

Compared:

* RGB spatial learning
* FFT spectral learning
* SRM residual forensic learning

---

## 2. Forensic Feature Fusion

Implemented:

```text
RGB + FFT + SRM fusion architecture
```

---

## 3. Explainable AI

Integrated Grad-CAM visualization.

---

## 4. Real Deployment

Built complete:

* training pipeline
* inference backend
* browser extension frontend

---

# Challenges Faced

## 1. CPU-Based Training

Training was performed primarily on:

* AMD Radeon 5500M GPU (limited support)
* CPU fallback training
* 16 GB RAM system

Optimization strategies were necessary.

---

## 2. FFT/SRM Instability

Initial FFT/SRM model performed poorly.

Problems fixed:

* FFT centering using fftshift
* SRM normalization
* first-layer adaptation
* preprocessing consistency

Performance improved:

```text
88.7% → 91.3%
```

---

# Final Conclusion

The project successfully demonstrates:

* high-accuracy deepfake detection
* forensic-domain feature integration
* explainable AI
* deployment-ready architecture
* comparative deepfake research

The RGB EfficientNet model achieved the highest practical accuracy:

```text
94.6%
```

The FFT/SRM forensic model demonstrated:

* spectral-domain learning
* residual forensic analysis
* robustness-oriented architecture

This project combines:

* computer vision
* deep learning
* image forensics
* explainable AI
* practical deployment

into a complete real-world deepfake detection system.

---

# Future Work

Potential future improvements:

* Ensemble learning
* Dual-stream architectures
* Cross-dataset evaluation
* Video deepfake detection
* Mobile deployment
* Vision Transformers
* Attention-based forensic fusion

---

# Author

Final Semester Research Project

DeepFake Detection Browser Extension using EfficientNet, FFT, and SRM Forensics.
