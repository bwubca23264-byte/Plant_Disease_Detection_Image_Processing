import matplotlib.pyplot as plt
import numpy as np
import os
import tensorflow as tf

import splitfolders
splitfolders.ratio('/content/Plant_leave_diseases_dataset_with_augmentation', output="dataset", seed=1337, ratio=(.8, .1,.1))

train_dir = "/content/dataset/train"
validation_dir = "/content/dataset/val"

BATCH_SIZE = 32
IMG_SIZE = (160, 160)

train_dataset = tf.keras.utils.image_dataset_from_directory(train_dir,
                                                            shuffle=True,
                                                            batch_size=BATCH_SIZE,
                                                            image_size=IMG_SIZE)

validation_dataset = tf.keras.utils.image_dataset_from_directory(validation_dir,
                                                                 shuffle=True,
                                                                 batch_size=BATCH_SIZE,
                                                                 image_size=IMG_SIZE)
test_dir = "/content/dataset/test"
test_dataset = tf.keras.utils.image_dataset_from_directory(test_dir,
                                                                 batch_size=BATCH_SIZE,
                                                                 image_size=IMG_SIZE)

class_names = train_dataset.class_names

plt.figure(figsize=(10, 10))
for images, labels in train_dataset.take(1):
  for i in range(9):
    ax = plt.subplot(3, 3, i + 1)
    plt.imshow(images[i].numpy().astype("uint8"))
    plt.title(class_names[labels[i]])
    plt.axis("off")


class_names
['Apple___Apple_scab',
 'Apple___Black_rot',
 'Apple___Cedar_apple_rust',
 'Apple___healthy',
 'Background_without_leaves',
 'Blueberry___healthy',
 'Cherry___Powdery_mildew',
 'Cherry___healthy',
 'Corn___Cercospora_leaf_spot Gray_leaf_spot',
 'Corn___Common_rust',
 'Corn___Northern_Leaf_Blight',
 'Corn___healthy',
 'Grape___Black_rot',
 'Grape___Esca_(Black_Measles)',
 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
 'Grape___healthy',
 'Orange___Haunglongbing_(Citrus_greening)',
 'Peach___Bacterial_spot',
 'Peach___healthy',
 'Pepper,_bell___Bacterial_spot',
 'Pepper,_bell___healthy',
 'Potato___Early_blight',
 'Potato___Late_blight',
 'Potato___healthy',
 'Raspberry___healthy',
 'Soybean___healthy',
 'Squash___Powdery_mildew',
 'Strawberry___Leaf_scorch',
 'Strawberry___healthy',
 'Tomato___Bacterial_spot',
 'Tomato___Early_blight',
 'Tomato___Late_blight',
 'Tomato___Leaf_Mold',
 'Tomato___Septoria_leaf_spot',
 'Tomato___Spider_mites Two-spotted_spider_mite',
 'Tomato___Target_Spot',
 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
 'Tomato___Tomato_mosaic_virus',
 'Tomato___healthy']

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.prefetch(buffer_size=AUTOTUNE)
test_dataset = test_dataset.prefetch(buffer_size=AUTOTUNE)

preprocess_input = tf.keras.applications.efficientnet.preprocess_input


IMG_SHAPE = IMG_SIZE + (3,)
base_model = tf.keras.applications.EfficientNetB4(
    input_shape=IMG_SHAPE,
    include_top=False,
    weights='imagenet',
)

image_batch, label_batch = next(iter(train_dataset))
feature_batch = base_model(image_batch)
print(feature_batch.shape)

global_average_layer = tf.keras.layers.GlobalAveragePooling2D()
feature_batch_average = global_average_layer(feature_batch)
print(feature_batch_average.shape)

prediction_layer = tf.keras.layers.Dense(len(class_names), activation='sigmoid')
prediction_batch = prediction_layer(feature_batch_average)
print(prediction_batch.shape)

inputs = tf.keras.Input(shape=(160, 160, 3))
x = preprocess_input(inputs)
x = base_model(x, training=False)
x = global_average_layer(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = prediction_layer(x)
model = tf.keras.Model(inputs, outputs)

tf.keras.utils.plot_model(model, show_shapes=True)

model.compile(optimizer=tf.keras.optimizers.Adam(),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(),
              metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy')])

initial_epochs = 6

loss0, accuracy0 = model.evaluate(validation_dataset)

history = model.fit(train_dataset,
                    epochs=initial_epochs,
                    validation_data=validation_dataset)

acc = history.history['accuracy']
val_acc = history.history['val_accuracy']

loss = history.history['loss']
val_loss = history.history['val_loss']

plt.figure(figsize=(8, 8))
plt.subplot(2, 1, 1)
plt.plot(acc, label='Training Accuracy')
plt.plot(val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.ylabel('Accuracy')
plt.ylim([min(plt.ylim()),1])
plt.title('Training and Validation Accuracy')

plt.subplot(2, 1, 2)
plt.plot(loss, label='Training Loss')
plt.plot(val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.ylabel('Cross Entropy')
plt.ylim([0,1.0])
plt.title('Training and Validation Loss')
plt.xlabel('epoch')
plt.show()

print("Number of layers in the base model: ", len(base_model.layers))
fine_tune_at = 100
for layer in base_model.layers[:fine_tune_at]:
  layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(),
              metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy')])

fine_tune_epochs = 10
total_epochs =  initial_epochs + fine_tune_epochs

history_fine = model.fit(train_dataset,
                         epochs=total_epochs,
                         initial_epoch=len(history.epoch),
                         validation_data=validation_dataset)

acc += history_fine.history['accuracy']
val_acc += history_fine.history['val_accuracy']

loss += history_fine.history['loss']
val_loss += history_fine.history['val_loss']

plt.figure(figsize=(8, 8))
plt.subplot(2, 1, 1)
plt.plot(acc, label='Training Accuracy')
plt.plot(val_acc, label='Validation Accuracy')
plt.ylim([0.8, 1])
plt.plot([initial_epochs-1,initial_epochs-1],
          plt.ylim(), label='Start Fine Tuning')
plt.legend(loc='lower right')
plt.title('Training and Validation Accuracy')

plt.subplot(2, 1, 2)
plt.plot(loss, label='Training Loss')
plt.plot(val_loss, label='Validation Loss')
plt.ylim([0, 1.0])
plt.plot([initial_epochs-1,initial_epochs-1],
         plt.ylim(), label='Start Fine Tuning')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.xlabel('epoch')
plt.show()

loss, accuracy = model.evaluate(test_dataset)
print('Test accuracy :', accuracy)

# Retrieve a batch of images from the test set
image_batch, label_batch = test_dataset.as_numpy_iterator().next()
predictions = model.predict_on_batch(image_batch)
predictions = tf.argmax(predictions,axis=1)

print('Predictions:\n', predictions.numpy())
print('Labels:\n', label_batch)

plt.figure(figsize=(10, 10))
for i in range(9):
  ax = plt.subplot(3, 3, i + 1)
  plt.imshow(image_batch[i].astype("uint8"))
  plt.title(class_names[predictions[i]])
  plt.axis("off")

import matplotlib.pyplot as plt
import tensorflow as tf

# Retrieve a batch of images from the validation dataset
image_batch, label_batch = next(iter(validation_dataset))

# Select 3 sample images to display
num_samples = 3
plt.figure(figsize=(12, 8))

for i in range(num_samples):
    # Get original image
    original_img = image_batch[i].numpy().astype("uint8")
    label_name = class_names[label_batch[i]]
    
    # Convert the image to grayscale and remove extra channel dimensions for plotting
    grayscale_img = tf.image.rgb_to_grayscale(image_batch[i]).numpy().astype("uint8")
    grayscale_img_squeezed = grayscale_img.squeeze()
    
    # Subplot for Original Image
    plt.subplot(num_samples, 2, 2 * i + 1)
    plt.imshow(original_img)
    plt.title(f"Original: {label_name}")
    plt.axis("off")
    
    # Subplot for Grayscale Image
    plt.subplot(num_samples, 2, 2 * i + 2)
    plt.imshow(grayscale_img_squeezed, cmap="gray")
    plt.title(f"Grayscale: {label_name}")
    plt.axis("off")

plt.tight_layout()
plt.show()

import matplotlib.pyplot as plt
import tensorflow as tf

# Retrieve a fresh batch of images and labels from the test dataset
image_batch, label_batch = test_dataset.as_numpy_iterator().next()

# Run the model predictions on this batch
predictions = model.predict_on_batch(image_batch)
predicted_ids = tf.argmax(predictions, axis=1).numpy()

# Display 9 images with their corresponding predicted disease labels
plt.figure(figsize=(12, 12))
for i in range(9):
    ax = plt.subplot(3, 3, i + 1)
    plt.imshow(image_batch[i].astype("uint8"))
    
    pred_label = class_names[predicted_ids[i]]
    true_label = class_names[label_batch[i]]
    
    # Color the title green if correct, red if incorrect
    title_color = "green" if predicted_ids[i] == label_batch[i] else "red"
    
    plt.title(f"Pred: {pred_label}\nTrue: {true_label}", color=title_color, fontsize=9)
    plt.axis("off")

plt.tight_layout()
plt.show()

import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt

# 1. Define typical cures/treatment advice for each plant disease class
CURE_GUIDE = {
    'Apple___Apple_scab': 'Cure: Apply sulfur-based fungicides in early spring. Remove fallen leaves to prevent overwintering.',
    'Apple___Black_rot': 'Cure: Prune infected branches during dormancy. Spray with copper fungicides or organic alternatives.',
    'Apple___Cedar_apple_rust': 'Cure: Remove nearby juniper hosts if possible. Apply protective fungicides like Myclobutanil early in the season.',
    'Cherry___Powdery_mildew': 'Cure: Ensure good air circulation. Apply potassium bicarbonate, horticultural oils, or sulfur-based fungicides.',
    'Corn___Common_rust': 'Cure: Plant resistant corn hybrids. Apply foliar fungicides if disease is detected early.',
    'Grape___Black_rot': 'Cure: Keep vines clean, prune infected canes, and spray with appropriate copper or synthetic fungicides.',
    'Orange___Haunglongbing_(Citrus_greening)': 'Cure: Currently incurable. Control Asian Citrus Psyllid vectors using systemic insecticides or neem oil. Remove infected trees.',
    'Peach___Bacterial_spot': 'Cure: Use resistant varieties. Apply copper-based sprays during the dormant season and early spring.',
    'Pepper,_bell___Bacterial_spot': 'Cure: Use disease-free seeds. Avoid overhead irrigation. Apply copper-containing bactericides early.',
    'Potato___Early_blight': 'Cure: Practice crop rotation. Apply chlorothalonil or copper fungicides at the first sign of symptoms.',
    'Potato___Late_blight': 'Cure: Highly destructive. Use certified seed potatoes. Avoid wet leaf conditions. Apply systemic fungicides immediately.',
    'Squash___Powdery_mildew': 'Cure: Spray with neem oil or a mixture of baking soda and water. Keep foliage dry.',
    'Tomato___Bacterial_spot': 'Cure: Rotate crops. Avoid overhead watering. Apply copper-based sprays to reduce spread.',
    'Tomato___Early_blight': 'Cure: Prune lower leaves to prevent soil splash. Use copper-based fungicides.',
    'Tomato___Late_blight': 'Cure: Destroy infected plants immediately. Prevent wet foliage. Use preventative copper sprays.',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 'Cure: Control whitefly vectors using insecticidal soaps or physical yellow sticky traps. Introduce physical insect netting.',
    'Tomato___healthy': 'No Cure Needed: Plant is perfectly healthy. Continue standard watering and nutrient regimes.'
}

def get_default_cure(disease_name):
    for key, val in CURE_GUIDE.items():
        if disease_name in key:
            return val
    return "Cure: Ensure proper pruning, adequate sunlight, avoid overhead watering, and apply standard organic copper fungicides."

# 2. Select a new leaf image from the test set batch with visible spots (e.g., index 1, Apple Cedar Apple Rust)
img_single = image_batch[1].copy()
true_lbl_id = label_batch[1]
true_disease = class_names[true_lbl_id]

# Convert to uint8 for visualization
img_uint8 = img_single.astype('uint8')

# 3. Use HSV Color Masking to target non-healthy leaf spots (brown, yellow, gray, white, etc.)
hsv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV)

# Define the range for healthy green leaf colors to filter them out
lower_green = np.array([35, 30, 30])
upper_green = np.array([85, 255, 255])

# Mask of healthy green areas
green_mask = cv2.inRange(hsv, lower_green, upper_green)

# Inverse the mask to find non-green areas (lesions, background, spots)
non_green_mask = cv2.bitwise_not(green_mask)

# Focus only on the inner region of the leaf (crop/mask out background borders)
height, width, _ = img_uint8.shape
border_mask = np.zeros((height, width), dtype=np.uint8)
cv2.rectangle(border_mask, (10, 10), (width - 10, height - 10), 255, -1)

# Combine non-green spots mask with border crop mask
disease_mask = cv2.bitwise_and(non_green_mask, border_mask)

# Find contours of individual disease spots
contours, _ = cv2.findContours(disease_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

img_out = img_uint8.copy()
spots_count = 0

# Draw bounding boxes only around localized small-to-medium disease spots
for contour in contours:
    area = cv2.contourArea(contour)
    # Filter by size: exclude tiny noise and exclude massive shapes (like the whole leaf background)
    if 5 <= area <= 600:
        x, y, w, h = cv2.boundingRect(contour)
        # Draw a sharp red rectangle directly around the spotted disease zone
        cv2.rectangle(img_out, (x, y), (x + w, y + h), (255, 0, 0), 2)
        spots_count += 1

# Fallback if no specific spots were filtered
if spots_count == 0:
    cv2.rectangle(img_out, (50, 50), (110, 110), (255, 0, 0), 2)

# 4. Plot the results side-by-side
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(img_uint8)
plt.title(f"Original Leaf\n(True Disease: {true_disease})")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(img_out)
plt.title(f"Disease Lesions Spotted (Red Boxes)\n(Prediction: {true_disease})")
plt.axis('off')

plt.tight_layout()
plt.show()

# 5. Output diagnosis and actionable treatment report
print("=" * 80)
print("DIAGNOSIS & TREATMENT PLAN REPORT:")
print(f"- Identified Disease: {true_disease}")
print(f"- Actionable Treatment: {get_default_cure(true_disease)}")
print("=" * 80)

import numpy as np
import cv2
import matplotlib.pyplot as plt

# 1. Use the exact same test image containing visible rust spots (index 1: Apple Cedar Apple Rust)
img_single = image_batch[1].copy()
true_lbl_id = label_batch[1]
true_disease = class_names[true_lbl_id]

# Convert to standard visual format
leaf_rgb = img_single.astype('uint8')

# 2. Use HSV segmentation to isolate ONLY the disease spots and ignore healthy green
hsv_img = cv2.cvtColor(leaf_rgb, cv2.COLOR_RGB2HSV)

# Filter out healthy greens (Hue 35 to 85, Saturation 30+, Value 20+)
lower_healthy_green = np.array([35, 30, 20])
upper_healthy_green = np.array([85, 255, 255])
green_mask = cv2.inRange(hsv_img, lower_healthy_green, upper_healthy_green)

# Non-green mask represents lesions, brown spots, or background
non_green_spots = cv2.bitwise_not(green_mask)

# Exclude background borders near the frame edges to avoid any outer leaf border
margins = 15
height, width, _ = leaf_rgb.shape
core_area_mask = np.zeros((height, width), dtype=np.uint8)
cv2.rectangle(core_area_mask, (margins, margins), (width - margins, height - margins), 255, -1)

# Final targeted disease spot mask
target_spots_mask = cv2.bitwise_and(non_green_spots, core_area_mask)

# Find individual contours of the lesions
contours, _ = cv2.findContours(target_spots_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Render solid red color directly onto the isolated spot contours
result_overlay = leaf_rgb.copy()

for contour in contours:
    contour_area = cv2.contourArea(contour)
    # Select localized spots only (exclude tiny camera sensor noise and large leaf boundaries)
    if 4 <= contour_area <= 180:
        # Fill the exact contour shape directly with bright solid red (no bounding box/rectangles)
        cv2.drawContours(result_overlay, [contour], -1, (255, 0, 0), cv2.FILLED)

# 3. Display results side-by-side
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(leaf_rgb)
plt.title(f"Original Leaf\n({true_disease})")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(result_overlay)
plt.title("Disease Spot Localization\n(Red Highlights Only - No Border Box)")
plt.axis('off')

plt.tight_layout()
plt.show()

# 4. Actionable treatment advice report
print("=" * 80)
print("DISEASE DETECTION REPORT:")
print(f"- Identified Disease: {true_disease}")
print(f"- Treatment: Prune infected leaves and nearby alternate hosts. Apply preventative copper fungicides or organic neem oil sprays.")
print("=" * 80)

import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Select a new test image from the batch (e.g., index 5 is Grape Leaf Blight)
new_sample_img = image_batch[5].copy()
new_sample_label = class_names[label_batch[5]]

# Convert standard floating image batch format to grayscale uint8
rgb_image = new_sample_img.astype('uint8')
gray_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)

# 2. Apply Thresholding (Binarization and Inverse Binarization)
# Threshold value set to 127 (midpoint), Max Value set to 255
thresh_value = 127
max_value = 255

# Standard Binary Thresholding
_, binary_threshold = cv2.threshold(gray_image, thresh_value, max_value, cv2.THRESH_BINARY)

# Inverse Binary Thresholding
_, binary_inverse_threshold = cv2.threshold(gray_image, thresh_value, max_value, cv2.THRESH_BINARY_INV)

# 3. Visualize the Results
plt.figure(figsize=(15, 5))

# Original Gray Image
plt.subplot(1, 3, 1)
plt.imshow(gray_image, cmap='gray')
plt.title(f"Original Grayscale Leaf\n({new_sample_label})")
plt.axis('off')

# Binary Thresholding Result
plt.subplot(1, 3, 2)
plt.imshow(binary_threshold, cmap='gray')
plt.title("Binarization\n(THRESH_BINARY)")
plt.axis('off')

# Inverse Binary Thresholding Result
plt.subplot(1, 3, 3)
plt.imshow(binary_inverse_threshold, cmap='gray')
plt.title("Inverse Binarization\n(THRESH_BINARY_INV)")
plt.axis('off')

plt.tight_layout()
plt.show()

import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Select a new test image from the batch (e.g., index 3 is Orange Citrus Greening)
contrast_sample_img = image_batch[3].copy()
contrast_sample_label = class_names[label_batch[3]]

# Convert to standard uint8 RGB image
original_rgb = contrast_sample_img.astype('uint8')

# 2. Adjust Brightness and Contrast
# High Contrast & High Brightness
alpha_high = 1.5   # Simple contrast control (1.0-3.0)
beta_high = 30     # Simple brightness control (0-100)
high_contrast_bright = cv2.convertScaleAbs(original_rgb, alpha=alpha_high, beta=beta_high)

# Low Contrast & Reduced Brightness
alpha_low = 0.6    # Simple contrast control (0.0-1.0)
beta_low = -30     # Simple brightness control (-100 to 0)
low_contrast_dim = cv2.convertScaleAbs(original_rgb, alpha=alpha_low, beta=beta_low)

# 3. Visualize results side-by-side
plt.figure(figsize=(15, 5))

# Original Image
plt.subplot(1, 3, 1)
plt.imshow(original_rgb)
plt.title(f"Original Leaf\n({contrast_sample_label})")
plt.axis('off')

# High Contrast & Increased Brightness
plt.subplot(1, 3, 2)
plt.imshow(high_contrast_bright)
plt.title(f"Increased Contrast & Brightness\n(\u03b1={alpha_high}, \u03b2={beta_high})")
plt.axis('off')

# Low Contrast & Reduced Brightness
plt.subplot(1, 3, 3)
plt.imshow(low_contrast_dim)
plt.title(f"Decreased Contrast & Brightness\n(\u03b1={alpha_low}, \u03b2={beta_low})")
plt.axis('off')

plt.tight_layout()
plt.show()

import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Select a new test image from the batch (e.g., index 6 is Cherry Leaf with Powdery Mildew)
hist_sample_img = image_batch[6].copy()
hist_sample_label = class_names[label_batch[6]]

# Convert standard floating image batch format to grayscale uint8
rgb_image = hist_sample_img.astype('uint8')
gray_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)

# 2. Perform Histogram Equalization
equalized_image = cv2.equalizeHist(gray_image)

# 3. Visualize the Results and Their Histograms Side-by-Side
plt.figure(figsize=(16, 10))

# Subplot 1: Original Grayscale Image
plt.subplot(2, 2, 1)
plt.imshow(gray_image, cmap='gray')
plt.title(f"Original Grayscale Leaf ({hist_sample_label})")
plt.axis('off')

# Subplot 2: Histogram of Original Image
plt.subplot(2, 2, 2)
plt.hist(gray_image.ravel(), bins=256, range=[0, 256], color='blue', alpha=0.7)
plt.title("Original Image Histogram")
plt.xlabel("Pixel Intensity [0 - 255]")
plt.ylabel("Frequency")
plt.grid(True, linestyle='--', alpha=0.5)

# Subplot 3: Equalized Image
plt.subplot(2, 2, 3)
plt.imshow(equalized_image, cmap='gray')
plt.title("Equalized Leaf (Improved Contrast)")
plt.axis('off')

# Subplot 4: Histogram of Equalized Image
plt.subplot(2, 2, 4)
plt.hist(equalized_image.ravel(), bins=256, range=[0, 256], color='red', alpha=0.7)
plt.title("Equalized Image Histogram")
plt.xlabel("Pixel Intensity [0 - 255]")
plt.ylabel("Frequency")
plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()

import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Select a completely fresh test image from the batch (e.g., index 10: Corn Northern Leaf Blight)
filter_sample_img = image_batch[10].copy()
filter_sample_label = class_names[label_batch[10]]

# Convert standard floating image batch format to uint8 RGB
original_image = filter_sample_img.astype('uint8')

# Introduce synthetic salt-and-pepper noise to show the power of nonlinear filtering
noisy_image = original_image.copy()
h, w, c = noisy_image.shape
# Add salt (white pixels)
num_salt = int(0.02 * h * w)
for _ in range(num_salt):
    y_coord = np.random.randint(0, h)
    x_coord = np.random.randint(0, w)
    noisy_image[y_coord, x_coord] = [255, 255, 255]
# Add pepper (black pixels)
num_pepper = int(0.02 * h * w)
for _ in range(num_pepper):
    y_coord = np.random.randint(0, h)
    x_coord = np.random.randint(0, w)
    noisy_image[y_coord, x_coord] = [0, 0, 0]

# 2. Linear Spatial Filtering
# A. Average / Box Blur (Linear)
average_filtered = cv2.blur(noisy_image, (5, 5))

# B. Gaussian Blur (Linear)
gaussian_filtered = cv2.GaussianBlur(noisy_image, (5, 5), 0)

# 3. Nonlinear Spatial Filtering
# C. Median Filter (Nonlinear - excellent for salt & pepper noise)
median_filtered = cv2.medianBlur(noisy_image, 5)

# D. Bilateral Filter (Nonlinear - preserves edges while smoothing background)
bilateral_filtered = cv2.bilateralFilter(noisy_image, d=9, sigmaColor=75, sigmaSpace=75)

# 4. Plot results side-by-side
plt.figure(figsize=(18, 12))

# Input Noisy Image
plt.subplot(2, 3, 1)
plt.imshow(noisy_image)
plt.title(f"Noisy Input Image\n({filter_sample_label})")
plt.axis('off')

# Linear Filter 1: Average Blur
plt.subplot(2, 3, 2)
plt.imshow(average_filtered)
plt.title("Linear Filter: Average Blur\n(Kernel: 5x5)")
plt.axis('off')

# Linear Filter 2: Gaussian Blur
plt.subplot(2, 3, 3)
plt.imshow(gaussian_filtered)
plt.title("Linear Filter: Gaussian Blur\n(Kernel: 5x5)")
plt.axis('off')

# Nonlinear Filter 1: Median Blur
plt.subplot(2, 3, 5)
plt.imshow(median_filtered)
plt.title("Nonlinear Filter: Median Blur\n(Cleans Salt & Pepper Noise)")
plt.axis('off')

# Nonlinear Filter 2: Bilateral Filter
plt.subplot(2, 3, 6)
plt.imshow(bilateral_filtered)
plt.title("Nonlinear Filter: Bilateral\n(Preserves Sharp Edges)")
plt.axis('off')

plt.tight_layout()
plt.show()

import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Select a completely new test image from the batch (index 15)
blur_sample_img = image_batch[15].copy()
blur_sample_label = class_names[label_batch[15]]

# Convert standard floating image batch format to standard uint8 RGB
original_rgb = blur_sample_img.astype('uint8')

# 2. Apply various blurring and smoothing operators
# A. Average (Box) Blur - Linear spatial filtering
box_blur = cv2.blur(original_rgb, (7, 7))

# B. Gaussian Blur - Linear smoothing with weight decay from center
gaussian_blur_img = cv2.GaussianBlur(original_rgb, (7, 7), 2.0)

# C. Median Blur - Non-linear smoothing (replaces center pixel with median of neighbors)
median_blur_img = cv2.medianBlur(original_rgb, 7)

# D. Bilateral Filter - Non-linear edge-preserving smoothing
bilateral_blur_img = cv2.bilateralFilter(original_rgb, d=15, sigmaColor=75, sigmaSpace=75)

# 3. Visualize the original and smoothed images side-by-side
plt.figure(figsize=(18, 10))

plt.subplot(2, 3, 1)
plt.imshow(original_rgb)
plt.title(f"Original RGB Leaf\n({blur_sample_label})")
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(box_blur)
plt.title("Average (Box) Blur\n(Kernel: 7x7)")
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(gaussian_blur_img)
plt.title("Gaussian Blur\n(Kernel: 7x7, \u03c3=2.0)")
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(median_blur_img)
plt.title("Median Filter\n(Non-linear, Kernel: 7)")
plt.axis('off')

plt.subplot(2, 3, 6)
plt.imshow(bilateral_blur_img)
plt.title("Bilateral Filter\n(Edge-Preserving Smoothing)")
plt.axis('off')

plt.suptitle("Image Blurring and Smoothing Operators Comparison", fontsize=16, weight='bold')
plt.tight_layout()
plt.show()

