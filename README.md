# Plant Leaf Disease Detection and Lesion Localization System

## Author
* **Name:** Akash Paul (`bwubca23264-byte`)
* **Department:** Department of Computational Sciences — Brainware University
* **GitHub:** [@bwubca23264-byte](https://github.com/bwubca23264-byte)

A deep transfer learning and OpenCV image processing project built and executed entirely in **Google Colab** to classify **39 plant health and disease categories** and visually localize disease lesions on leaf surfaces—without any web app or Flask deployment.

## Project Overview

Early detection of plant leaf diseases helps protect crop health and prevent yield loss. Manual visual inspection is slow and easily affected by lighting changes, shadows, and visual similarity between diseases.

This project combines:

1. **Deep Transfer Learning & Partial Fine-Tuning (`EfficientNetB4`)** for multi-crop, multi-disease leaf classification across **61,486 augmented leaf images (39 classes)**.
2. **Classical OpenCV Image Processing & HSV Spot Localization** for grayscale inspection, binary/inverse thresholding, brightness/contrast scaling, histogram equalization, noise filtering, and lesion highlighting with treatment guidance.

## Key Features & Contributions

* **Large 39-Class Leaf Data Pipeline:** Fetches the 905.29 MB Mendeley leaf dataset (`dataset.zip`), extracts all **61,486 augmented images** across **39 categories**, and partitions them via `splitfolders.ratio` (seed `1337`, ratio `80:10:10`) into:
  * **Training Set:** `49,179` images
  * **Validation Set:** `6,139` images
  * **Test Set:** `6,168` images
* **EfficientNetB4 Transfer Learning & Fine-Tuning:** Uses a Keras Functional model built on pretrained `EfficientNetB4` (`include_top=False`, ImageNet weights) with `GlobalAveragePooling2D`, `Dropout(0.2)`, and `Dense(39, activation='sigmoid')`. Trains the frozen head for `6` initial epochs, then unfreezes `EfficientNetB4` from **layer index 100 out of 475 base layers** for `10` fine-tuning epochs (`16` total epochs), achieving **90.82%** and **95.61%** test accuracy across runs.
* **OpenCV Leaf Image Analysis & Lesion Localization:** Evaluates RGB-to-grayscale conversion, thresholding at `127`, linear brightness/contrast adjustment, histogram equalization, `2%` salt-and-pepper noise denoising, and HSV green-mask contour spot localization with red highlights and cure recommendations.
* **Model Persistence:** Saves the trained `.keras` model directly to **Google Drive** for future reuse.

## Dataset Details

* **Source:** Mendeley Data (`Plant_leave_diseases_dataset_with_augmentation`, 39 classes, 61,486 images).
* **Input Resolution:** Resized to `160 x 160` RGB (`(160, 160, 3)`).
* **Batching & Performance:** `BATCH_SIZE = 32` with `tf.data.AUTOTUNE` `.prefetch()` and `tf.keras.applications.efficientnet.preprocess_input`.

### Supported 39 Classes

| Crop / Category | Classes Included |
| :--- | :--- |
| **Apple** | Apple Scab, Black Rot, Cedar Apple Rust, Healthy |
| **Cherry** | Powdery Mildew, Healthy |
| **Corn** | Cercospora Leaf Spot (Gray Leaf Spot), Common Rust, Northern Leaf Blight, Healthy |
| **Grape** | Black Rot, Esca (Black Measles), Leaf Blight (Isariopsis Leaf Spot), Healthy |
| **Peach & Pepper** | Peach Bacterial Spot, Peach Healthy, Bell Pepper Bacterial Spot, Bell Pepper Healthy |
| **Potato** | Early Blight, Late Blight, Healthy |
| **Tomato** | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy |
| **Other Crops & Background** | Blueberry Healthy, Orange Huanglongbing (Citrus Greening), Raspberry Healthy, Soybean Healthy, Squash Powdery Mildew, Strawberry Leaf Scorch, Strawberry Healthy, Background Without Leaves |

## Model Architecture & Training Pipeline

1. **Backbone & Head:**
   * Input tensor: `(32, 160, 160, 3)`
   * `EfficientNetB4` (`include_top=False`, `weights='imagenet'`) $\rightarrow$ `(32, 5, 5, 1792)` feature maps
   * `GlobalAveragePooling2D()` $\rightarrow$ `(32, 1792)` feature vector
   * `Dropout(0.2)`
   * `Dense(39, activation='sigmoid')` $\rightarrow$ `(32, 39)` output probabilities
2. **Compilation:**
   * **Optimizer:** `Adam`
   * **Loss Function:** `SparseCategoricalCrossentropy`
   * **Metric:** `SparseCategoricalAccuracy`
3. **Two-Stage Training Strategy:**
   * **Stage 1 (Frozen Backbone):** `6` epochs with `base_model` frozen (`2` trainable variables) to train the classification head cleanly.
   * **Stage 2 (Partial Fine-Tuning):** Unfreeze layers `100` to `475` (`333` trainable variables) and train for `10` additional epochs (`16` total epochs) to adapt high-level feature maps to leaf lesion textures.

## OpenCV Image Processing & Disease Spot Localization

All image processing experiments are executed directly on leaf batches in Google Colab:

* **RGB to Grayscale Conversion:** Converts 3-channel RGB leaves into single-channel intensity maps (`tf.image.rgb_to_grayscale` and `cv2.cvtColor`) to inspect structural spots without color cues.
* **Binary & Inverse Thresholding ($T = 127$):** Applies `cv2.THRESH_BINARY` and `cv2.THRESH_BINARY_INV` at midpoint `127` (`max_value = 255`) to separate dark lesions from brighter leaf surfaces.
* **Brightness & Contrast Scaling (`cv2.convertScaleAbs`):** Compares high contrast/brightness ($\alpha = 1.5, \beta = 30$) and low contrast/dimness ($\alpha = 0.6, \beta = -30$) against the original leaf.
* **Histogram Equalization (`cv2.equalizeHist`):** Redistributes clustered grayscale pixel intensities across `[0, 255]` and plots before/after frequency histograms.
* **Noise Filtering & Smoothing Comparison:** Injects synthetic **2% salt-and-pepper noise** (`[255, 255, 255]` and `[0, 0, 0]` pixels) and compares:
  * *Linear Filters:* Average/Box Blur (`cv2.blur`) and Gaussian Blur (`cv2.GaussianBlur`)
  * *Nonlinear Filters:* Median Filter (`cv2.medianBlur` — removes salt-and-pepper dots cleanly) and Bilateral Filter (`cv2.bilateralFilter` — preserves sharp leaf edges)
* **HSV Green-Masking & Lesion Localization:**
  * Converts RGB leaves to HSV color space and masks healthy green tissue via `cv2.inRange` (`[35, 30, 30]` to `[85, 255, 255]` for box mode; `[35, 30, 20]` to `[85, 255, 255]` for filled-contour mode).
  * Inverts the green mask (`cv2.bitwise_not`) and masks out outer image margins (`10 px` or `15 px` border) via `cv2.bitwise_and`.
  * Extracts external lesion contours (`cv2.findContours`) and highlights localized spots with **red bounding boxes** (`5 <= area <= 600`) or **solid red contour fills** (`4 <= contour_area <= 180`), paired with an actionable cure/treatment report.

## Experimental Results & Visual Outputs

* **Unseen Test Accuracy:** Reached **90.82%** and **95.61%** (`0.95606` across 193 test batches) on the `6,168`-image unseen test set.
* **Summary of Visual Outputs (Figures 1–9):**
  * **Figure 1:** Test evaluation 3x3 sample grid showing model predictions on unseen test leaf images.
  * **Figure 2:** Side-by-side original RGB and grayscale view of 3 validation leaf samples.
  * **Figure 3:** Fresh test batch 3x3 prediction grid with green and red titles for match or mismatch against true labels.
  * **Figure 4:** HSV green-masked contour localization with solid red filled spots on leaf lesions.
  * **Figure 5:** Grayscale leaf thresholding with standard and inverse binary outputs at threshold 127.
  * **Figure 6:** Leaf brightness and contrast scaling at high and low settings beside the original leaf.
  * **Figure 7:** Grayscale leaf histogram equalization with before and after intensity histograms.
  * **Figure 8:** Leaf with 2% salt-and-pepper noise compared across average, Gaussian, median, and bilateral filters.
  * **Figure 9:** Clean RGB test leaf compared across average blur, Gaussian blur, median filter, and bilateral filter.

## Environment & Libraries Used

Designed to run in **Google Colab** (GPU runtime) with **Google Drive** mounted for saving the `.keras` model.

```bash
pip install -q tensorflow opencv-python matplotlib numpy split-folders
```

* `tensorflow` — Data loading (`image_dataset_from_directory`), `AUTOTUNE` prefetching, `EfficientNetB4` transfer learning, fine-tuning, and model evaluation.
* `opencv-python` (`cv2`) — Thresholding, brightness/contrast scaling, histogram equalization, spatial filtering, HSV masking, and contour spot localization.
* `numpy` — Array manipulation, mask generation, and synthetic salt-and-pepper noise injection.
* `matplotlib` — Multi-panel image grids, histogram charts, and accuracy/loss visualizations.
* `split-folders` — Stratified train/validation/test directory splitting.

## How to Run in Google Colab

1. **Download & Extract Dataset:** Download `dataset.zip` (905.29 MB) from Mendeley Data using `wget` with a browser `User-Agent` header and unzip into `/content/Plant_leave_diseases_dataset_with_augmentation`.
2. **Split Dataset:** Run `splitfolders.ratio(..., seed=1337, ratio=(.8, .1, .1))` to create `train`, `val`, and `test` folders.
3. **Train & Fine-Tune:** Build the `EfficientNetB4` Functional model, train the frozen head for `6` epochs, unfreeze from layer `100`, and fine-tune for `10` epochs.
4. **Evaluate & Run OpenCV Analysis:** Evaluate on `test_dataset`, run the grayscale, thresholding, contrast, histogram, noise filtering, and HSV spot localization cells, and save the trained `.keras` model to Google Drive.
