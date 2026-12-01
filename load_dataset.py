
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# 1. Load CIFAR-10 dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# 2. Define class names
class_names = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

# 3. Display dataset information
print("CIFAR-10 Dataset Loaded Successfully!")

print("\nTraining Images:", x_train.shape)
print("Training Labels:", y_train.shape)

print("\nTesting Images:", x_test.shape)
print("Testing Labels:", y_test.shape)

# 4. Display image properties
print("\nImage Shape:", x_train[0].shape)
print("Pixel Value Range:", x_train.min(), "to", x_train.max())

# 5. Display first 10 images
plt.figure(figsize=(12, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i])
    plt.title(class_names[int(y_train[i][0])])
    plt.axis("off")

plt.tight_layout()
plt.show()
