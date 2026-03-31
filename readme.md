# Image Denoising using Convolutional Autoencoder with MLOps

## Overview
This project uses a Convolutional Autoencoder to remove noise from handwritten digit images from the MNIST dataset.  
The trained model is served using FastAPI, tracked using MLflow, and containerized using Docker.

## Features
- Image denoising using deep learning
- Convolutional autoencoder model
- MLflow experiment tracking
- FastAPI inference API
- Docker support

## Tech Stack
- Python
- TensorFlow
- FastAPI
- MLflow
- Docker
- MNIST dataset

## Project Structure
```text
image-denoising-mlops/
│
├── data/
├── saved_model/
├── outputs/
├── mlruns/
├── src/
│   ├── train.py
│   ├── predict.py
│   ├── app.py
│   ├── utils.py
│
├── requirements.txt
├── Dockerfile
├── README.md