# 🌿 Plant-Disease-Detection-System

**Smart Agriculture - Plant Disease Detection Using Leaf Image Processing**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x%20%7C%20Keras-FF6F00.svg?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Flask](https://img.shields.io/badge/Flask-Web%20Framework-000000.svg?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Bootstrap](https://img.shields.io/badge/Bootstrap-v5.3.3-7952B3.svg?logo=bootstrap&logoColor=white)](https://getbootstrap.com/)
[![Architecture](https://img.shields.io/badge/Model-EfficientNetB4-2E7D32.svg)](#model-architecture--performance)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-90.82%25-brightgreen.svg)](#model-architecture--performance)

An end-to-end deep learning and full-stack web application designed to detect and classify plant leaf diseases early and accurately. Built on an **EfficientNetB4** convolutional neural network trained across **39 plant health and disease categories**, the web interface enables users to upload a leaf image and receive instant disease identification, root-cause diagnostics, and actionable treatment recommendations.

---

## 📋 Table of Contents

- [Key Features](#-key-features)
- [Model Architecture & Performance](#-model-architecture--performance)
- [Project Directory Structure](#-project-directory-structure)
- [Tech Stack](#-tech-stack)
- [Installation & Setup Guide](#-installation--setup-guide)
  - [Step 1: Clone the Repository](#step-1-clone-the-repository)
  - [Step 2: Create & Activate a Virtual Environment](#step-2-create--activate-a-virtual-environment)
  - [Step 3: Install Dependencies](#step-3-install-dependencies)
  - [Step 4: Download and Place the Pre-Trained Model](#step-4-download-and-place-the-pre-trained-model)
  - [Step 5: Configure the Model Path in `app.py`](#step-5-configure-the-model-path-in-apppy)
- [Running the Application](#-running-the-application)
- [Application Workflow & Sample Output](#-application-workflow--sample-output)
- [Supported Plant & Disease Classes (39 Categories)](#-supported-plant--disease-classes-39-categories)
- [Author](#-author)

---

## ✨ Key Features

- **High-Accuracy Deep Learning Inference:** Powered by a fine-tuned **EfficientNetB4** transfer-learning architecture trained on **61,486 augmented plant leaf images**, achieving **90.82% test accuracy**.
- **39-Class Multi-Crop Coverage:** Recognizes healthy leaves and 38 distinct fungal, bacterial, viral, and pest-induced diseases across 14+ crop species (including Apple, Tomato, Potato, Corn, Grape, Pepper, Rice/Plant varieties, and more).
- **Actionable Agronomic Guidance:** Beyond label prediction, the system maps each detected condition to structured **Disease Name**, **Root Cause**, and **Recommended Cure/Treatment** insights.
- **Responsive Dark-Themed Web UI (`PHASAL`):** Clean, mobile-friendly frontend built with **Bootstrap v5.3.3** and custom CSS animations for seamless image uploads (`PNG` / `JPEG`) and side-by-side visual diagnostic cards.
- **Lightweight Flask Backend:** Fast local inference pipeline using `tf.keras.models.load_model()` with automatic image preprocessing and upload handling.

---

## 🧠 Model Architecture & Performance

| Metric / Parameter | Specification |
| :--- | :--- |
| **Base Backbone** | EfficientNetB4 (Transfer Learning / Fine-Tuned) |
| **Total Dataset Size** | 61,486 Augmented Leaf Images |
| **Total Output Classes** | 39 Categories (Healthy + Diseased + Background) |
| **Input Image Format** | RGB (`PNG`, `JPG`, `JPEG`) |
| **Model Serialization** | Keras Native Format (`.keras` / `.h5`) |
| **Test Accuracy** | **90.82%** |

---

## 🌱 Supported Plant & Disease Classes (39 Categories)

The model classifies images across the following **39 classes**:

| Crop / Category | Recognized Conditions |
| :--- | :--- |
| **Apple** | Apple Scab, Black Rot, Cedar Apple Rust, Healthy |
| **Blueberry** | Healthy |
| **Cherry** | Powdery Mildew, Healthy |
| **Corn (Maize)** | Cercospora Leaf Spot (Gray Leaf Spot), Common Rust, Northern Leaf Blight, Healthy |
| **Grape** | Black Rot, Esca (Black Measles), Leaf Blight (Isariopsis Leaf Spot), Healthy |
| **Orange** | Haunglongbing (Citrus Greening) |
| **Peach** | Bacterial Spot, Healthy |
| **Pepper (Bell)** | Bacterial Spot, Healthy |
| **Potato** | Early Blight, Late Blight, Healthy |
| **Raspberry** | Healthy |
| **Soybean** | Healthy |
| **Squash** | Powdery Mildew |
| **Strawberry** | Leaf Scorch, Healthy |
| **Tomato** | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites (Two-Spotted), Target Spot, Tomato Yellow Leaf Curl Virus, Tomato Mosaic Virus, Healthy |
| **Background** | Background Without Leaves (Non-leaf rejection class) |

---

## 👨‍💻 Author

**Akash Paul** (`bwubca23264-byte`)  
Department of Computational Sciences — Brainware University  
GitHub: [@bwubca23264-byte](https://github.com/bwubca23264-byte)
