
import tensorflow as tf
import numpy as np
from sklearn.model_selection import train_test_split

# 1. Load CIFAR-10 dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# 2. Normalize images (0 to 1)
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# 3. Split training data into training and validation sets
x_train, x_val, y_train, y_val = train_test_split(
    x_train,
    y_train,
    test_size=0.10,
    random_state=42,
    stratify=y_train
)

# 4. Display dataset shapes
print("Data Preprocessing Completed!")

print("\nTraining Data:", x_train.shape)
print("Training Labels:", y_train.shape)

print("\nValidation Data:", x_val.shape)
print("Validation Labels:", y_val.shape)

print("\nTesting Data:", x_test.shape)
print("Testing Labels:", y_test.shape)

# 5. Check normalization
print("\nMinimum Pixel Value:", x_train.min())
print("Maximum Pixel Value:", x_train.max())

# 6. Check class distribution
print("\nTraining Class Distribution:")
print(np.bincount(y_train.flatten()))
