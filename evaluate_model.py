
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# 1. Define class names
class_names = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

# 2. Load CIFAR-10 test dataset
(_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# 3. Load best trained model
model = tf.keras.models.load_model("best_cnn_model.keras")

print("Model Loaded Successfully!")

# 4. Make predictions
print("\nPredicting test images...")

predictions = model.predict(x_test, batch_size=64)

y_pred = np.argmax(predictions, axis=1)
y_true = y_test.flatten()

# 5. Evaluate model
test_loss, test_accuracy = model.evaluate(
    x_test, y_test, batch_size=64, verbose=1
)

print("\nModel Evaluation Results")
print("------------------------")
print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")

# 6. Classification report
print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=class_names
))

# 7. Generate confusion matrix
cm = confusion_matrix(y_true, y_pred)

print("\nConfusion Matrix:")
print(cm)

# 8. Visualize confusion matrix
plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("CNN Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()

plt.savefig("confusion_matrix.png")
plt.show()

print("\nEvaluation Completed Successfully!")
