# Python-Code-for-Artificial-Intelligence-and-Neural-Networks-assignment
# This repository contain the code for the assignment which is written in Python.  


# Install required packages
!pip install kagglehub tensorflow numpy matplotlib scikit-learn
import kagglehub
import os

# Download MNIST dataset
dataset_path = kagglehub.dataset_download("hichamachahboun/mnist-handwritten-digits")

print("Dataset location:", dataset_path)
print("Files:", os.listdir(dataset_path))
# Load Image Arrays

import numpy as np

# Load NumPy arrays
X_train_val = np.load(os.path.join(dataset_path, "train_images.npy"))
y_train_val = np.load(os.path.join(dataset_path, "train_labels.npy"))
X_test = np.load(os.path.join(dataset_path, "test_images.npy"))
y_test = np.load(os.path.join(dataset_path, "test_labels.npy"))

print("Train/Val images shape:", X_train_val.shape)
print("Test images shape:", X_test.shape)
# Pre-Processing
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

# Normalise pixel values
X_train_val = X_train_val.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# Flatten 28x28 images → 784 vector
X_train_val = X_train_val.reshape(-1, 784)
X_test = X_test.reshape(-1, 784)

# Train-validation split (80/20)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.2,
    random_state=42
)

# One-hot encoding
y_train = to_categorical(y_train, 10)
y_val = to_categorical(y_val, 10)
y_test = to_categorical(y_test, 10)

print("Final train shape:", X_train.shape)
# Neural Network Constructor

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

def create_network(hidden_activation):
    model = Sequential()

    # Input + 6 hidden layers
    model.add(Dense(256, activation=hidden_activation, input_shape=(784,)))
    model.add(Dense(192, activation=hidden_activation))
    model.add(Dense(128, activation=hidden_activation))
    model.add(Dense(96, activation=hidden_activation))
    model.add(Dense(64, activation=hidden_activation))
    model.add(Dense(32, activation=hidden_activation))

    # Output layer
    model.add(Dense(10, activation='softmax'))

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model
    # Train Model with Sigmoid

sigmoid_net = create_network('sigmoid')

history_sigmoid = sigmoid_net.fit(
    X_train, y_train,
    epochs=12,
    batch_size=128,
    validation_data=(X_val, y_val),
    verbose=1
)

sig_loss, sig_acc = sigmoid_net.evaluate(X_test, y_test, verbose=0)

print("Sigmoid Test Accuracy:", sig_acc)
# Train Model with Tanh


tanh_net = create_network('tanh')

history_tanh = tanh_net.fit(
    X_train, y_train,
    epochs=12,
    batch_size=128,
    validation_data=(X_val, y_val),
    verbose=1
)

tanh_loss, tanh_acc = tanh_net.evaluate(X_test, y_test, verbose=0)

print("Tanh Test Accuracy:", tanh_acc)
# Performance Comparison Plot

import matplotlib.pyplot as plt

plt.figure()
plt.bar(["Sigmoid", "Tanh"], [sig_acc, tanh_acc])
plt.ylabel("Test Accuracy")
plt.title("Activation Function Comparison")
plt.show()
# Probability Distribution Example

import random

index = random.randint(0, len(X_test)-1)
sample = X_test[index].reshape(1, 784)

probs = tanh_net.predict(sample)
predicted_digit = np.argmax(probs)

print("Predicted Digit:", predicted_digit)
print("Probability Distribution:", probs)

plt.imshow(X_test[index].reshape(28,28), cmap='gray')
plt.axis('off')
plt.show()
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# Predict classes
y_pred_probs = tanh_net.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = np.argmax(y_test, axis=1)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - Tanh Model")
plt.show()

# Precision, Recall, F1
print("Classification Report:\n")
print(classification_report(y_true, y_pred))

