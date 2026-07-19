import tensorflow as tf
from tensorflow.keras.datasets import mnist
import numpy as np

# Load the saved model
model = tf.keras.models.load_model("handwritten_model.keras")

# Load the MNIST test dataset
(_, _), (x_test, y_test) = mnist.load_data()

# Normalize and reshape the images
x_test = x_test / 255.0
x_test = x_test.reshape(-1, 28, 28, 1)

# Choose an image (change the index to test different digits)
index = 25

# Predict
prediction = model.predict(np.expand_dims(x_test[index], axis=0))

predicted_digit = np.argmax(prediction)

print(f"Actual Digit    : {y_test[index]}")
print(f"Predicted Digit : {predicted_digit}")