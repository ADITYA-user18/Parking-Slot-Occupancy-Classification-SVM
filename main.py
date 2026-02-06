# -------------------------------------------------------
# 1. IMPORT REQUIRED LIBRARIES
# -------------------------------------------------------

import os                  # For working with folders and file paths
import pickle              # For saving the trained model

import numpy as np         # Numerical operations

from skimage.io import imread        # To read images
from skimage.transform import resize # To resize images

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC          # Support Vector Classifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix


# -------------------------------------------------------
# 2. DATASET PATH AND CLASS NAMES
# -------------------------------------------------------

# Path to dataset folder
# This folder must contain: empty/ and not_empty/
input_dir = "dataset"

# Order matters!
# empty     -> label 0
# not_empty -> label 1
categories = ["empty", "not_empty"]


# -------------------------------------------------------
# 3. LISTS TO STORE DATA AND LABELS
# -------------------------------------------------------

data = []     # Will store image pixel values (numbers)
labels = []   # Will store corresponding labels (0 or 1)


# -------------------------------------------------------
# 4. READ IMAGES AND PREPARE DATA
# -------------------------------------------------------

for label, category in enumerate(categories):
    # label    -> 0 or 1
    # category -> folder name

    folder_path = os.path.join(input_dir, category)

    for file in os.listdir(folder_path):

        # Full path of image
        img_path = os.path.join(folder_path, file)

        # Read image from disk
        img = imread(img_path)

        # Resize image to fixed size
        # All images MUST be same size for SVC
        img = resize(img, (32, 32))

        # Convert image to 1D array (numbers)
        img_flat = img.flatten()

        # Store data and label
        data.append(img_flat)
        labels.append(label)


# -------------------------------------------------------
# 5. CONVERT LISTS TO NUMPY ARRAYS
# -------------------------------------------------------

data = np.array(data)
labels = np.array(labels)


# -------------------------------------------------------
# 6. SPLIT DATA INTO TRAINING AND TESTING
# -------------------------------------------------------

# 80% for training, 20% for testing
x_train, x_test, y_train, y_test = train_test_split(
    data,
    labels,
    test_size=0.2,
    shuffle=True,
    stratify=labels
)


# -------------------------------------------------------
# 7. CREATE SVC CLASSIFIER
# -------------------------------------------------------

# SVC tries to separate empty vs not_empty using a boundary
svc = SVC()


# -------------------------------------------------------
# 8. GRID SEARCH (AUTOMATIC PARAMETER TUNING)
# -------------------------------------------------------

# C     -> how strict the classifier is
# gamma -> how closely it looks at details
param_grid = {
    "C": [1, 10, 100, 1000],
    "gamma": [0.01, 0.001, 0.0001]
}

# GridSearch tries all combinations and finds the best one
grid = GridSearchCV(svc, param_grid)

# Train model on training data
grid.fit(x_train, y_train)


# -------------------------------------------------------
# 9. TEST THE BEST MODEL
# -------------------------------------------------------

# Best trained model
best_model = grid.best_estimator_

# Predict labels for test data
y_pred = best_model.predict(x_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy * 100:.2f}%")

cm = confusion_matrix(y_test, y_pred)
print(cm)
# -------------------------------------------------------
# 10. SAVE THE TRAINED MODEL
# -------------------------------------------------------

# Save model to file so it can be used later
with open("svc_parking_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("Model saved as svc_parking_model.pkl")
