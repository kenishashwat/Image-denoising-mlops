import os
import numpy as np
import mlflow
import mlflow.tensorflow
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D
from tensorflow.keras.callbacks import EarlyStopping

from src.utils import add_noise, save_comparison

# Create folders if not present
os.makedirs("saved_model", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("mlruns", exist_ok=True)

# Set MLflow experiment
mlflow.set_experiment("Image_Denoising_Autoencoder")

# Parameters
noise_factor = 0.5
epochs = 3
batch_size = 128

# Load dataset
(x_train, _), (x_test, _) = mnist.load_data()

# Normalize
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Reshape to (28, 28, 1)
x_train = np.reshape(x_train, (len(x_train), 28, 28, 1))
x_test = np.reshape(x_test, (len(x_test), 28, 28, 1))

# Add noise
x_train_noisy = add_noise(x_train, noise_factor=noise_factor)
x_test_noisy = add_noise(x_test, noise_factor=noise_factor)

# Build convolutional autoencoder
input_img = Input(shape=(28, 28, 1))

# Encoder
x = Conv2D(32, (3, 3), activation="relu", padding="same")(input_img)
x = MaxPooling2D((2, 2), padding="same")(x)
x = Conv2D(32, (3, 3), activation="relu", padding="same")(x)
encoded = MaxPooling2D((2, 2), padding="same")(x)

# Decoder
x = Conv2D(32, (3, 3), activation="relu", padding="same")(encoded)
x = UpSampling2D((2, 2))(x)
x = Conv2D(32, (3, 3), activation="relu", padding="same")(x)
x = UpSampling2D((2, 2))(x)
decoded = Conv2D(1, (3, 3), activation="sigmoid", padding="same")(x)

autoencoder = Model(input_img, decoded)
autoencoder.compile(optimizer="adam", loss="binary_crossentropy")

autoencoder.summary()

early_stop = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)

with mlflow.start_run():
    mlflow.log_param("noise_factor", noise_factor)
    mlflow.log_param("epochs", epochs)
    mlflow.log_param("batch_size", batch_size)
    mlflow.log_param("model_type", "Convolutional Autoencoder")

    history = autoencoder.fit(
        x_train_noisy,
        x_train,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        validation_data=(x_test_noisy, x_test),
        callbacks=[early_stop]
    )

    # Log final metrics
    final_train_loss = history.history["loss"][-1]
    final_val_loss = history.history["val_loss"][-1]

    mlflow.log_metric("train_loss", final_train_loss)
    mlflow.log_metric("val_loss", final_val_loss)

    # Save loss plot
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    loss_plot_path = "outputs/loss_curve.png"
    plt.savefig(loss_plot_path)
    plt.close()

    mlflow.log_artifact(loss_plot_path)

    # Predict on test images
    denoised_imgs = autoencoder.predict(x_test_noisy[:10])

    comparison_path = "outputs/comparison.png"
    save_comparison(x_test[:10], x_test_noisy[:10], denoised_imgs, comparison_path, n=10)
    mlflow.log_artifact(comparison_path)

    # Save model
    model_path = "saved_model/denoising_autoencoder.keras"
    autoencoder.save(model_path)
    mlflow.log_artifact(model_path)

print("\nTraining completed successfully.")
print("Model saved at: saved_model/denoising_autoencoder.keras")
print("Outputs saved in outputs/ folder")