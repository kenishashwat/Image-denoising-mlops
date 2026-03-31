import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import mnist
from src.utils import add_noise, save_comparison

os.makedirs("outputs", exist_ok=True)

model = load_model("saved_model/denoising_autoencoder.keras")

(_, _), (x_test, _) = mnist.load_data()

x_test = x_test.astype("float32") / 255.0
x_test = np.reshape(x_test, (len(x_test), 28, 28, 1))

x_test_noisy = add_noise(x_test, noise_factor=0.5)

denoised = model.predict(x_test_noisy[:10])

save_comparison(
    clean=x_test[:10],
    noisy=x_test_noisy[:10],
    denoised=denoised,
    save_path="outputs/predict_comparison.png",
    n=10
)

print("Prediction successful.")
print("Saved at outputs/predict_comparison.png")