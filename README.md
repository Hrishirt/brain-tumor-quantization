# Brain Tumor Quantization

Exploring model compression techniques on a VGG-style brain tumor MRI classifier using PyTorch.
Compares FP32 baseline against Post-Training Quantization (PTQ) and Quantization-Aware Training (QAT).

## Dataset
[Brain Tumor Classification MRI](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri) — 4 classes: glioma, meningioma, pituitary, no tumor.

## Model
Compact VGG-style CNN trained from scratch on 224×224 MRI scans.

## Results

| Model | Size (KB) | Latency (ms) | Speedup | Compression | Accuracy |
|-------|-----------|--------------|---------|-------------|----------|
| FP32  | 584.8     | 1.53         | 1.0×    | 1.0×        | 87.99%   |
| PTQ   | 159.9     | 0.57         | 2.7×    | 3.7×        | 88.02%   |
| QAT   | 159.9     | 0.57         | 2.7×    | 3.7×        | 88.14%   |

## Techniques
- **PTQ** — Static INT8 quantization with calibration. No retraining required.
- **QAT** — Fake-quantization fine-tuning over 2 epochs, allowing the model to adapt weights to quantization error before conversion.

## Backend
Uses `qnnpack` backend — optimized for ARM/embedded hardware.

## Requirements
- torch
- torchvision
- kagglehub
