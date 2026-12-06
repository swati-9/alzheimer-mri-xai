# 🧠 XAI-Based Alzheimer's Disease Classification using Brain MRI

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0-EE4C2C?logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/Backend-Flask-000000?logo=flask&logoColor=white)
![Docker](https://img.shields.io/badge/Deploy-Docker-2496ED?logo=docker&logoColor=white)
![XAI](https://img.shields.io/badge/Explainability-Grad--CAM-orange)
![Status](https://img.shields.io/badge/Purpose-Educational-lightgrey)

A deep learning web application that reads a brain MRI scan, predicts the **stage of Alzheimer's disease**, and **shows which regions of the brain influenced the decision** using Grad-CAM heatmaps.

The model combines a pretrained **EfficientNet-B0** with a custom **CBAM attention module**, reaching **98% test accuracy** and a **weighted F1-score of 0.97** on a held-out test set.

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Open_App-brightgreen?style=for-the-badge)](https://alzheimer-mri-xai.onrender.com)

> 🔗 **Live website:** https://alzheimer-mri-xai.onrender.com
>
> ⏳ Hosted on Render's free plan. If the app has been idle, the first load can take 30 to 60 seconds to wake up, so please wait.

> ⚠️ **Disclaimer:** This project is for **educational and research purposes only**. It is **not a medical device** and must not be used to diagnose, treat, or make decisions about any patient. Always consult a qualified medical professional.

---

## 📑 Table of Contents

1. [Overview](#-overview)
2. [Key Features](#-key-features)
3. [How It Works](#-how-it-works)
4. [Model Architecture](#-model-architecture)
5. [Dataset](#-dataset)
6. [Training Details](#-training-details)
7. [Results](#-results)
8. [Web Application](#-web-application)
9. [Project Structure](#-project-structure)
10. [Installation and Local Setup](#-installation-and-local-setup)
11. [Run with Docker](#-run-with-docker)
12. [API Reference](#-api-reference)
13. [Deployment](#-deployment)
14. [Limitations](#-limitations)
15. [Future Scope](#-future-scope)
16. [Tech Stack](#-tech-stack)
17. [References](#-references)
18. [Team](#-team)

---

## 📌 Overview

Alzheimer's disease is a progressive neurological disorder that slowly damages memory, thinking and behaviour. MRI scans show early signs such as shrinkage of the hippocampus and thinning of the cortex, but reading them manually is slow, needs expert knowledge, and is easy to get wrong in the early stages when changes are very subtle.

Deep learning models can classify MRI scans quickly, but they often behave like **"black boxes"**: they give an answer without explaining it. Doctors are reluctant to trust a prediction they cannot verify.

**This project addresses that gap.** It does not only predict the disease stage. It also uses **Explainable AI (XAI)** to highlight the exact areas of the scan the model looked at, so a human can check whether the model is focusing on medically relevant regions.

### Objectives

- Build an accurate deep learning model that classifies Alzheimer's stages from MRI images.
- Add XAI (Grad-CAM saliency maps) so predictions are transparent and easy to inspect.
- Improve feature learning by combining EfficientNet-B0 with a **CBAM attention module**.
- Preprocess and augment MRI data carefully, without damaging medical features.
- Evaluate with accuracy, precision, recall, F1-score and confusion matrices.
- Deliver everything through a simple web interface that anyone can use.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| **4-class classification** | Non-Demented, Very Mild Demented, Mild Demented, Moderate Demented |
| **Attention mechanism** | CBAM (channel + spatial attention) on top of EfficientNet-B0 |
| **Explainable output** | Grad-CAM heatmap overlaid on the original MRI |
| **Confidence scores** | Probability for every class, not just the top prediction |
| **Test-time augmentation** | Five augmented views averaged for more stable predictions |
| **Two web interfaces** | A patient-friendly page and a dark-themed clinical dashboard |
| **PDF report** | Downloadable personalised report (generated in the browser with jsPDF) |
| **3D brain view** | Interactive 3D visualisation in the clinical dashboard (Three.js) |
| **CPU friendly** | Runs on ordinary CPU hardware, no GPU needed for inference |
| **Containerised** | Docker setup for reproducible deployment |

---

## 🔄 How It Works

```mermaid
flowchart LR
    A[Upload MRI<br/>JPG / PNG / DICOM] --> B[Preprocess<br/>Resize 224x224 + Normalize]
    B --> C[EfficientNet-B0<br/>feature extraction]
    C --> D[CBAM attention<br/>channel + spatial]
    D --> E[Pooling + Dropout<br/>+ Linear classifier]
    E --> F[Prediction<br/>stage + confidence]
    D --> G[Grad-CAM<br/>heatmap]
    F --> H[Report and dashboard]
    G --> H
```

**Step by step**

1. The user enters a name and uploads a brain MRI image.
2. The image is resized to **224 × 224** and normalised with ImageNet mean and standard deviation.
3. The model extracts features, applies attention, and outputs probabilities for the four classes.
4. Grad-CAM is computed from the last convolutional layer to produce a heatmap.
5. The app returns the predicted stage, confidence, class probabilities, the original image, the heatmap overlay and region activation values.
6. The user views the result and can download a PDF report.

---

## 🏗️ Model Architecture

```
Input MRI (3 x 224 x 224)
        │
        ▼
EfficientNet-B0 backbone (ImageNet pretrained, last 7 blocks fine-tuned)
        │      output: 1280 feature maps
        ▼
CBAM attention module
   ├── Channel attention  (avg-pool + max-pool → shared MLP → sigmoid)
   └── Spatial attention  (channel avg + max → 7x7 conv → sigmoid)
        │
        ▼
Global average pooling
        │
        ▼
Dropout (0.4)
        │
        ▼
Fully connected layer (1280 → 4 classes)
```

### Why these components?

- **EfficientNet-B0:** a compact, accurate backbone that keeps the model small (the saved weights are only about **17 MB**) and fast on CPU.
- **CBAM (Convolutional Block Attention Module):** teaches the network *what* (channels) and *where* (spatial positions) to focus on, which helps with subtle structural changes in the brain.
- **Grad-CAM:** uses gradients flowing into the final convolutional layer to build a heatmap showing which areas supported the predicted class.
- **Dropout (0.4) and partial fine-tuning:** reduce overfitting on a medium-sized dataset.

---

## 🗂️ Dataset

- **Type:** Brain MRI slices (grayscale, converted to 3 channels for the pretrained backbone).
- **Classes:** `Non_Demented`, `Very_Mild_Demented`, `Mild_Demented`, `Moderate_Demented`.
- **Structure:** one folder per class (compatible with PyTorch `ImageFolder`).
- **Source:** a preprocessed Alzheimer's MRI dataset hosted on Kaggle, organised into `train` and `val` splits.

### Splitting and leakage prevention

To get an honest evaluation, the original validation folder was **de-duplicated** (using MD5 hashes) and then split **50 / 50 per class** into a new validation set and a separate **test set**. A leakage check confirms there is **no overlap** between train, validation and test images.

> The notebook in [`docs/`](docs/) contains the full data preparation code.

---

## 🏋️ Training Details

| Setting | Value |
|---|---|
| Framework | PyTorch / torchvision |
| Input size | 224 × 224 |
| Batch size | 16 |
| Optimizer | AdamW (weight decay 1e-4) |
| Learning rate | 5e-5 with 5-epoch linear warm-up, then cosine annealing |
| Max epochs | 100 |
| Early stopping | Patience of 25 epochs on validation accuracy |
| Loss | Cross-entropy with class weights and label smoothing (0.05) |
| Regularisation | Dropout 0.4, gradient clipping (max norm 1.0) |
| Fine-tuning | Last 7 EfficientNet feature blocks unfrozen |
| Hardware | GPU on Kaggle (training); CPU is enough for inference |

**Data augmentation (training only):** horizontal flip, small vertical flip, rotation (±15°), colour jitter (brightness/contrast), small translation and shear, and occasional grayscale. No augmentation is applied to validation or test images.

**Test-time augmentation (TTA × 5):** original, horizontal flip, +10° rotation, −10° rotation and a centre crop of a slightly enlarged image. The logits are summed before taking the final prediction.

---

## 📊 Results

| Metric | Score |
|---|---|
| **Test accuracy** | **98%** |
| **Weighted F1-score** | **0.97** |

**Observations**

- `Moderate_Demented` is classified most accurately.
- `Very_Mild_Demented` shows slight confusion with its neighbouring classes, which is expected because early-stage changes are very subtle.
- Training and validation curves move together, showing the model learns steadily without heavy overfitting.

Figures such as the confusion matrix, accuracy and loss curves, and Grad-CAM samples are generated in the notebook (`docs/final-destination-1.ipynb`) and described in the project report.

---

## 🌐 Web Application

The app is built with **Flask** and has two interfaces.

### 1. Patient interface (`index.html`)

- Clean landing page with a name field and an MRI upload box.
- After clicking **Analyse MRI**, the image is sent to the backend.
- The result page shows the predicted stage, confidence score, a plain-language explanation, the original MRI and the Grad-CAM overlay.
- A personalised **PDF report** can be downloaded (jsPDF).

### 2. Clinical workstation (`neuroscan_clinical_ui.html`)

- Dark-themed dashboard for medical professionals.
- Affected brain-region analysis and class probability breakdown.
- Model confidence metrics.
- Heatmap **intensity slider**.
- Interactive **3D brain visualisation** (Three.js).

---

## 📁 Project Structure

```
alzheimer-mri-xai/
├── app.py                        # Flask backend: model loading, inference, Grad-CAM
├── best_model.pth                # Trained model weights (~17 MB)
├── index.html                    # Patient interface
├── neuroscan_clinical_ui.html    # Clinical dashboard
├── requirements.txt              # Python dependencies
├── Dockerfile                    # Container build for deployment
├── README.md                     # This file
└── docs/
    ├── final-destination-1.ipynb # Training, evaluation and Grad-CAM notebook
    └── PROJECT_REPORT2026_BCA.pdf# Full project report
```

---

## 💻 Installation and Local Setup

### Prerequisites

- Python **3.10 or 3.11**
- `git`
- About 2 GB of free disk space (PyTorch is large)

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/swati-9/alzheimer-mri-xai.git
cd alzheimer-mri-xai

# 2. Create and activate a virtual environment
python -m venv venv

# Windows (PowerShell / CMD)
venv\Scripts\activate
# Windows (Git Bash) or Mac / Linux
source venv/bin/activate        # Git Bash: source venv/Scripts/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start the app
python app.py
```

Then open the address printed in the terminal, usually `http://localhost:7860` (check `app.py` and the `Dockerfile` for the exact port).

> 💡 **Tip:** To save memory and download size on machines without a GPU, install the CPU-only PyTorch build:
> `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`

---

## 🐳 Run with Docker

```bash
# Build the image
docker build -t alzheimer-mri-xai .

# Run the container (adjust the port if your Dockerfile uses a different one)
docker run -p 7860:7860 alzheimer-mri-xai
```

Open `http://localhost:7860` in your browser.

The production server uses **Gunicorn with 1 worker and a 120-second timeout**, so that model inference on CPU completes reliably.

---

## 🔌 API Reference

### `POST /predict`

Runs the model on an uploaded MRI image.

**Request:** `multipart/form-data`

| Field | Type | Description |
|---|---|---|
| `file` | image file | The brain MRI image (JPG / PNG / DICOM) |
| `name` | string | Patient name shown on the report |

**Response:** JSON containing

- the predicted class and confidence
- probabilities for all four classes
- the original image and Grad-CAM overlay (base64-encoded)
- region activation values used by the clinical dashboard

> The exact field names are defined in `app.py`. Check that file if you integrate with the API from another application.

**Example with `curl`:**

```bash
curl -X POST http://localhost:7860/predict \
  -F "file=@sample_mri.jpg" \
  -F "name=Test Patient"
```

---

## 🚀 Deployment

The project is containerised, so it can run anywhere Docker runs.

| Platform | Notes |
|---|---|
| **Hugging Face Spaces (Docker)** | Original deployment. Free CPU tier with 16 GB RAM is more than enough. |
| **Render** | Connect this repo, choose the Docker runtime. The free instance has limited memory, so a larger instance may be needed for PyTorch. |
| **Google Cloud Run / any Docker host** | Works with the provided `Dockerfile`. Allow at least 1 to 2 GB of memory. |

Make sure the app listens on the port the platform provides (often the `PORT` environment variable).

---


## ⚠️ Limitations

- Dataset size is limited for some classes, especially *Moderate Demented*.
- No real-time or prospective clinical testing has been done.
- Only 2D MRI slices are used. PET and CT imaging are not included.
- No deployment on edge or hospital hardware.
- Grad-CAM highlights are an aid for human review and do not prove medical correctness on their own.

---

## 🔭 Future Scope

- Integration with real-time hospital MRI systems (PACS).
- Training on larger and more diverse datasets, including 3D volumetric MRI.
- Hybrid CNN + Vision Transformer models for higher accuracy.
- Additional XAI methods such as Grad-CAM++, Integrated Gradients and LRP.
- A richer interactive diagnostic interface.
- Extending the pipeline to other neurological conditions.

---

## 🛠️ Tech Stack

| Area | Tools |
|---|---|
| Deep learning | PyTorch, torchvision, EfficientNet-B0 |
| Image processing | OpenCV, Pillow, NumPy |
| Evaluation and plots | scikit-learn, Matplotlib, Seaborn |
| Backend | Flask, Gunicorn |
| Frontend | HTML, CSS, JavaScript, jsPDF, Three.js |
| Deployment | Docker, Hugging Face Spaces |
| Experimentation | Kaggle Notebooks |

---

## 📚 References

1. S. Basaia et al., "Automated classification of Alzheimer's disease and mild cognitive impairment using MRI and deep learning," *NeuroImage: Clinical*, 2019.
2. K. He et al., "Deep Residual Learning for Image Recognition," *CVPR*, 2016.
3. R. R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization," *ICCV*, 2017.
4. A. Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale," *ICLR*, 2021.
5. Tamang et al., "Explainable AI for Alzheimer's Disease Diagnosis using MRI and Deep Learning," *Journal of Medical Imaging and Health Informatics*, 2022.
6. M. Tan and Q. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," *ICML*, 2019.
7. S. Woo et al., "CBAM: Convolutional Block Attention Module," *ECCV*, 2018.

---

## 👩‍💻 Team

Developed as a final-year project for the **Bachelor of Computer Applications (BCA), Session 2023-26**
**School of Computer Applications and Technology, Galgotias University, Greater Noida, India**

| Name | Enrollment No. |
|---|---|
| Swati Priya | 23SCSE1040205 |
| Kashish Bisht | 23SCSE1040139 |
| Ujjwala Tiwari | 23SCSE1040213 |

**Under the guidance of:** Dr. Akash Verma, Assistant Professor (SCAT)

---

<p align="center">
  Made with ❤️ for explainable and trustworthy AI in healthcare.
</p>
