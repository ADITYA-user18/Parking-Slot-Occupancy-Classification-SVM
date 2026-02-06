import pickle
import numpy as np
from skimage.io import imread
from skimage.transform import resize

# Load model
with open("svc_parking_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load a test image
img = imread("both.jpg")
img = resize(img, (32, 32))
img = img.flatten().reshape(1, -1)

# Predict
prediction = model.predict(img)

if prediction[0] == 0:
    print("EMPTY SLOT")
else:
    print("CAR PRESENT")
