import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os


def add_noise(images, noise_factor=0.5):
    noisy = images + noise_factor * np.random.normal(loc=0.0, scale=1.0, size=images.shape)
    noisy = np.clip(noisy, 0., 1.)
    return noisy


def save_comparison(clean, noisy, denoised, save_path, n=10):
    plt.figure(figsize=(18, 6))
    for i in range(n):
        # Noisy
        ax = plt.subplot(3, n, i + 1)
        plt.imshow(noisy[i].reshape(28, 28), cmap="gray")
        plt.title("Noisy")
        plt.axis("off")

        # Denoised
        ax = plt.subplot(3, n, i + 1 + n)
        plt.imshow(denoised[i].reshape(28, 28), cmap="gray")
        plt.title("Denoised")
        plt.axis("off")

        # Clean
        ax = plt.subplot(3, n, i + 1 + 2 * n)
        plt.imshow(clean[i].reshape(28, 28), cmap="gray")
        plt.title("Clean")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def preprocess_uploaded_image(image: Image.Image):
    image = image.convert("L")
    image = image.resize((28, 28))
    image_array = np.array(image).astype("float32") / 255.0
    image_array = image_array.reshape(1, 28, 28, 1)
    return image_array


def save_output_image(image_array, save_path):
    image_array = image_array.squeeze()
    image_array = (image_array * 255).astype("uint8")
    image = Image.fromarray(image_array)
    image.save(save_path)