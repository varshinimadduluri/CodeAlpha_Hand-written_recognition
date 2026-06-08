import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

# ==========================
# Load MNIST Dataset
# ==========================
(x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()

# Normalize
x_train = x_train / 255.0
x_test = x_test / 255.0

# Reshape for CNN
x_train = x_train.reshape((-1, 28, 28, 1))
x_test = x_test.reshape((-1, 28, 28, 1))

# ==========================
# Build CNN Model
# ==========================
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),

    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# ==========================
# Compile Model
# ==========================
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("Training Model...")

# ==========================
# Train Model
# ==========================
model.fit(
    x_train,
    y_train,
    epochs=5,
    validation_data=(x_test, y_test)
)

# ==========================
# Evaluate Model
# ==========================
loss, accuracy = model.evaluate(x_test, y_test)

print("\nTest Accuracy:", accuracy * 100, "%")

# ==========================
# Test on MNIST Sample
# ==========================
prediction = model.predict(x_test[:1])

print("\nMNIST Sample")
print("Predicted Digit:", np.argmax(prediction))
print("Actual Digit:", y_test[0])

plt.imshow(x_test[0].reshape(28, 28), cmap='gray')
plt.title(f"Predicted: {np.argmax(prediction)}")
plt.axis("off")
plt.show()

# ==========================
# Predict Your Handwritten Image
# ==========================

image_path = r"C:\Users\varsh\OneDrive\Documents\Desktop\code alpha\CodeAlpha_Handwritten_Recognition\test.png"

# Open image
img = Image.open(image_path).convert('L')

# Resize to MNIST size
img = img.resize((28, 28))

# Invert colors (MNIST = white digit on black background)
img = ImageOps.invert(img)

# Convert to array
img_array = np.array(img)

# Show processed image
plt.imshow(img_array, cmap='gray')
plt.title("Processed Image")
plt.axis("off")
plt.show()

# Normalize
img_array = img_array / 255.0

# Reshape for CNN
img_array = img_array.reshape(1, 28, 28, 1)

# Predict
prediction = model.predict(img_array)

predicted_digit = np.argmax(prediction)
confidence = np.max(prediction) * 100

print("\nYour Handwritten Digit Prediction:", predicted_digit)
print("Confidence: {:.2f}%".format(confidence))

print("\nProbabilities:")
for i, prob in enumerate(prediction[0]):
    print(f"Digit {i}: {prob:.4f}")