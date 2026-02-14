# Image Classification using TensorFlow & Keras
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt

# --- 1. DATASET: Load MNIST (Handwritten Digits) ---
print("Loading MNIST Dataset...")
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalize pixel values (0-255 to 0-1)
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

print(f"Training samples: {x_train.shape}")
print(f"Test samples: {x_test.shape}")

# --- 2. MODEL SELECTION: Build a Simple CNN Architecture ---
print("\nBuilding CNN Model...")
model = keras.Sequential([
    # Conv Layer 1
    layers.Conv2D(32, kernel_size=(3, 3), activation="relu", input_shape=(28, 28, 1)),
    layers.MaxPooling2D(pool_size=(2, 2)),
    
    # Conv Layer 2
    layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
    layers.MaxPooling2D(pool_size=(2, 2)),
    
    # Flatten
    layers.Flatten(),
    
    # Dense Layers
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(10, activation="softmax")
])

# Compile the model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print(model.summary())

# --- 3. TRAINING: Train the model on dataset ---
print("\nTraining the model...")
history = model.fit(
    x_train, y_train,
    batch_size=128,
    epochs=10,
    validation_split=0.1,
    verbose=1
)

# --- 4. EVALUATION: Test the model ---
print("\nEvaluating the model on test set...")
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

# --- 5. PREDICTIONS: Make predictions on new images ---
print("\nMaking predictions on test images...")
predictions = model.predict(x_test[:10])
predicted_labels = np.argmax(predictions, axis=1)

print("\nFirst 10 Predictions:")
for i in range(10):
    print(f"Image {i}: Predicted = {predicted_labels[i]}, Actual = {y_test[i]}")

# --- 6. VISUALIZATION: Show sample images ---
print("\nDisplaying sample images and predictions...")
plt.figure(figsize=(10, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i], cmap="gray")
    plt.title(f"Pred: {predicted_labels[i]}, True: {y_test[i]}")
    plt.axis("off")
plt.tight_layout()
plt.show()

# --- 7. SAVE MODEL ---
print("\nSaving model...")
model.save("image_classifier_model.h5")
print("Model saved as 'image_classifier_model.h5'")