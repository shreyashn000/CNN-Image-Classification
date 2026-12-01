# CNN-Based Image Classification

## Project Overview

This project implements a Convolutional Neural Network (CNN) using TensorFlow and Keras to classify images from the CIFAR-10 dataset.

## Objective

To develop an image classification model using deep learning techniques, data augmentation, regularization and performance evaluation.

## Dataset

- Dataset: CIFAR-10
- Total images: 60,000
- Training images: 45,000
- Validation images: 5,000
- Testing images: 10,000
- Image dimensions: 32 × 32 × 3
- Classes: 10

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## CNN Architecture

1. Input layer
2. Data augmentation
3. Convolutional layer (32 filters)
4. Max pooling
5. Convolutional layer (64 filters)
6. Max pooling
7. Convolutional layer (128 filters)
8. Max pooling
9. Flatten layer
10. Dense layer (128 neurons)
11. Dropout (0.5)
12. Softmax output layer (10 classes)

## Data Augmentation

- Random horizontal flipping
- Random rotation
- Random zoom
- Random contrast

## Model Training

- Optimizer: Adam
- Loss function: Sparse Categorical Crossentropy
- Maximum epochs: 20
- Early stopping: Implemented
- Batch size: 64

## Model Performance

**Test Accuracy: 75.55%**

The model was evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

## Project Files

- `load_dataset.py` – Dataset loading and visualization
- `preprocess.py` – Data preprocessing
- `augmentation.py` – Data augmentation demonstration
- `build_model.py` – CNN architecture
- `train_model.py` – Model training
- `evaluate_model.py` – Model evaluation
- `best_cnn_model.keras` – Best trained model
- `cnn_final_model.keras` – Final trained model
- `training_accuracy.png` – Accuracy graph
- `training_loss.png` – Loss graph
- `confusion_matrix.png` – Confusion matrix

## How to Run

1. Install Python.
2. Create and activate a virtual environment.
3. Install dependencies using `pip install -r requirements.txt`.
4. Run `python train_model.py` to train the model.
5. Run `python evaluate_model.py` to evaluate the model.

## Conclusion

A CNN-based image classification system was successfully developed using TensorFlow and CIFAR-10. The model achieved 75.55% test accuracy and demonstrated the use of convolutional layers, pooling, data augmentation, dropout and early stopping.
