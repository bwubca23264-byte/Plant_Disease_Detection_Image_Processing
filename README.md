# 🌿 Plant-Disease-Detection-System

**Smart Agriculture - Plant Disease Detection Using Leaf Image Processing**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x%20%7C%20Keras-FF6F00.svg?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Flask](https://img.shields.io/badge/Flask-Web%20Framework-000000.svg?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Bootstrap](https://img.shields.io/badge/Bootstrap-v5.3.3-7952B3.svg?logo=bootstrap&logoColor=white)](https://getbootstrap.com/)
[![Architecture](https://img.shields.io/badge/Model-EfficientNetB4-2E7D32.svg)](#model-architecture--performance)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-90.82%25-brightgreen.svg)](#model-architecture--performance)

An end-to-end deep learning and full-stack web application designed to detect and classify plant leaf diseases early and accurately. Built on an **EfficientNetB4** convolutional neural network trained across **39 plant health and disease categories**, the **PHASAL** web interface enables users to upload a leaf image and receive instant disease identification, root-cause diagnostics, and actionable treatment recommendations.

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

## 📂 Project Directory Structure

```text
Plant-Disease-Detection-System/
├── models/
│   └── your_model_file.keras       # Pre-trained EfficientNetB4 model weights
├── static/
│   ├── css/
│   │   ├── bootstrap.min.css       # Bootstrap v5.3.3 core stylesheet
│   │   └── style.css               # Custom PHASAL UI & carousel animations
│   ├── images/
│   │   └── logo.svg                # Brand logo & favicon
│   ├── js/
│   │   └── bootstrap.bundle.min.js # Bootstrap v5.3.3 JS bundle (with Popper)
│   └── uploads/                    # Runtime directory storing user-uploaded leaf images
├── templates/
│   └── home.html                   # Main Jinja2 web interface template
├── notebooks/
│   └── Plant_Disease_Training.ipynb # Model training, augmentation & evaluation notebook
├── app.py                          # Flask server, preprocessing & inference routes
├── plant_disease.json              # Knowledge base mapping class indices to name, cause & cure
├── requirements.txt                # Python package dependencies
└── README.md                       # Project documentation
```

---

## 🛠️ Tech Stack

- **Deep Learning & Computer Vision:** TensorFlow, Keras (`EfficientNetB4`), NumPy, Pillow / OpenCV
- **Backend Web Framework:** Python, Flask, Jinja2
- **Frontend & UI:** HTML5, CSS3, Bootstrap v5.3.3 (`bootstrap.min.css`, `bootstrap.bundle.min.js`)
- **Training Environment:** Jupyter Notebook / Google Colab (T4 GPU)

---

## 🚀 Installation & Setup Guide

Follow the steps below in order to set up and run the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/bwubca23264-byte/Plant-Disease-Detection-System.git
cd Plant-Disease-Detection-System
```

### Step 2: Create & Activate a Virtual Environment

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**On macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```
*(Core packages include `flask`, `tensorflow`, `numpy`, `pillow`, and `werkzeug`.)*

### Step 4: Download and Place the Pre-Trained Model

Because the trained model file exceeds GitHub's standard file size limit, download the pre-trained model weights from Google Drive and place them inside the `models/` directory:

1. **Download the Model:**
   - Open the shared [Google Drive Model Link](#) *(replace `#` with your active Google Drive share URL)* and click **Download** to save the `.keras` model file to your computer.
2. **Create the `models` Folder:**
   - From the root directory of the project, create the `models` directory if it does not already exist:
     ```bash
     mkdir models
     ```
3. **Move the Model into `models/`:**
   - Move the downloaded file into the `models/` folder (update the source path to match your Downloads folder):
     ```bash
     mv /path/to/downloaded/model.keras models/
     ```
4. **Verify the Setup:**
   - List the contents of the `models/` directory to confirm the file is in place:
     ```bash
     ls models
     ```
   - Expected output:
     ```text
     your_model_file.keras
     ```

### Step 5: Configure the Model Path in `app.py`

1. Open `app.py` in your code editor.
2. Locate **line 8** where the Keras model is loaded:
   ```python
   model = tf.keras.models.load_model("")
   ```
3. Update the empty string with the relative path to your downloaded model file:
   ```python
   model = tf.keras.models.load_model("models/your_model_file.keras")
   ```
   *(Replace `your_model_file.keras` with the exact filename inside `models/`.)*

---

## ▶️ Running the Application

1. Ensure your virtual environment is active and you are in the root project directory.
2. Start the Flask development server:
   ```bash
   python app.py
   ```
3. Once the server starts, open your browser and navigate to the local URL displayed in the terminal:
   ```text
   * Serving Flask app 'app'
   * Debug mode: on
   * Running on http://127.0.0.1:5000
   ```
4. Visit **`http://127.0.0.1:5000`** in your web browser.

---

## 🔍 Application Workflow & Sample Output

### How It Works

1. **Image Upload (`POST /upload/`):** The user selects a leaf image (`.png`, `.jpg`, or `.jpeg`) via the **PHASAL** upload form in `home.html` and clicks **Upload**.
2. **Preprocessing & Inference:** Flask saves the uploaded image, resizes and normalizes the tensor to match the EfficientNetB4 input pipeline, and runs `model.predict()`.
3. **Diagnostic Retrieval:** The predicted class index is matched against the disease knowledge base (`name`, `cause`, `cure`).
4. **Result Rendering:** The page re-renders with `result=True`, displaying the uploaded leaf alongside its diagnostic report inside `.result-box`.

### Example Diagnostic Output

When a leaf image (e.g., `Apple_tree_leaf.jpg`) is uploaded, the **PHASAL** interface displays:

```text
+-----------------------------------------------------------------------+
|  [Uploaded Leaf Image]   |  Apple___Apple_scab                        |
|                          |                                            |
|                          |  Cause: Fungus Venturia inaequalis. Thrives|
|                          |  in cool, wet spring weather and over-     |
|                          |  winters in fallen infected leaves.        |
|                          |                                            |
|                          |  Cure: Rake and destroy fallen leaves;     |
|                          |  prune trees for airflow; apply targeted   |
|                          |  fungicides (captan or myclobutanil) at    |
|                          |  green-tip stage.                          |
+-----------------------------------------------------------------------+
```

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
