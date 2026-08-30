RAVDESS Audio-Visual Emotion Recognition & Fusion

This repository contains the audio-visual emotion recognition and fusion subsystem

Overview

* **Dataset:** RAVDESS, with 8 emotion classes
* **Data split:** Actor-independent train/validation/test split
* **Audio branch:** ECAPA-TDNN
* **Video branch:** ResNet50
* **Fusion methods:** 3CNN with Modality Gating, Bilinear Fusion, Cross-Attention, and Late Fusion

Best Result

| Method                                         | Test Accuracy |   Macro-F1 |        UAR |
| ---------------------------------------------- | ------------: | ---------: | ---------: |
| Weighted Late Fusion (Audio 0.87 / Video 0.13) |    **70.83%** | **69.92%** | **71.09%** |

Repository Structure

* `src/preprocess/` — data preprocessing and feature alignment
* `src/models/` — early-fusion model implementations
* `src/fusion/` — late-fusion experiments and evaluation
* `configs/` — experiment configurations
* `outputs/` — evaluation metrics and reports

Tech Stack

Python, PyTorch, NumPy, SpeechBrain, OpenCV
