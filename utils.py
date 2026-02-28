import os
import cv2
import glob
from PIL import Image
from tqdm import tqdm

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

import torch
import torch.nn as nn
import torch.nn.functional as F


def plot_generated_grid(images, nrow=10, title="Generated Images Grid"):
    """
    Plots a nrow x nrow grid of images (expects images.shape = [nrow*nrow, C, H, W])
    """
    images = images.detach().cpu()
    if images.size(1) == 1:
        images = images.squeeze(1)  # For grayscale

    fig, axes = plt.subplots(nrow, nrow, figsize=(10, 10))
    fig.suptitle(title, fontsize=16)
    for i in range(nrow * nrow):
        row = i // nrow
        col = i % nrow
        axes[row, col].imshow(images[i], cmap='gray')
        axes[row, col].axis('off')
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.show()

def plot_generated_10_with_labels(images, title="Generated Images - One of Each Digit"):
    """
    Plots one image for each digit (0-9) from a batch of 100 images.
    Expects images.shape = [100, C, H, W] where first 10 are 0s, next 10 are 1s, etc.
    """
    images = images.detach().cpu()
    if images.size(1) == 1:
        images = images.squeeze(1)  # For grayscale

    # Select one image from each digit group (take the first image of each digit)
    selected_images = [images[i * 10] for i in range(10)]  # images[0], images[10], images[20], ..., images[90]
    labels = list(range(10))  # Digits 0 through 9

    fig, axes = plt.subplots(1, 10, figsize=(15, 2))
    fig.suptitle(title, fontsize=16)
    for i in range(10):
        axes[i].imshow(selected_images[i], cmap='gray')
        axes[i].set_title(f'{labels[i]}', fontsize=12)
        axes[i].axis('off')
    plt.tight_layout()
    plt.subplots_adjust(top=0.85)
    plt.show()

def create_training_animation(image_folder="MNIST-Coop", output_gif="training_progress.gif",
                             frame_duration=100, resize_ratio=0.7, frame_skip=1):
    """
    Create a GIF animation from saved training images.

    Args:
        image_folder (str): Path to folder containing generated images
        output_gif (str): Output GIF filename
        frame_duration (int): Duration of each frame in milliseconds
        resize_ratio (float): Ratio to resize images (0.0-1.0)
        frame_skip (int): Use every nth frame (1 = use all frames)
    """

    # Get all image files and sort by epoch number
    image_files = []
    for file in os.listdir(image_folder):
        if file.startswith("image_") and file.endswith(".png"):
            try:
                epoch_num = int(file.split('_')[1].split('.')[0])
                image_files.append((epoch_num, os.path.join(image_folder, file)))
            except (IndexError, ValueError):
                continue

    # Sort by epoch number
    image_files.sort(key=lambda x: x[0])

    if not image_files:
        print("❌ No images found in the specified folder")
        return

    print(f"📸 Found {len(image_files)} images for animation")

    # Create frames for GIF
    frames = []
    for i, (epoch, image_path) in enumerate(image_files):
        if i % frame_skip != 0:  # Skip frames based on frame_skip parameter
            continue

        try:
            # Open and optionally resize image
            img = Image.open(image_path)
            if resize_ratio != 1.0:
                new_size = (int(img.width * resize_ratio), int(img.height * resize_ratio))
                img = img.resize(new_size, Image.Resampling.LANCZOS)

            frames.append(img)
        except Exception as e:
            print(f"⚠️ Could not process {image_path}: {e}")

    # Save as GIF
    if frames:
        frames[0].save(
            output_gif,
            format='GIF',
            append_images=frames[1:],
            save_all=True,
            duration=frame_duration,
            loop=0  # 0 means infinite loop
        )
        print(f"✅ Animation saved as {output_gif}")
        print(f"   - Frames: {len(frames)}")
        print(f"   - Duration: {frame_duration}ms per frame")
        print(f"   - Total animation: {len(frames) * frame_duration / 1000:.1f} seconds")
        print(f"   - Frame skip: {frame_skip} (using every {frame_skip}th frame)")
    else:
        print("❌ No valid frames to create animation")

def generate_ordered_one_hot_noise(batch_size, n_classes, nz, samples_per_class=10, device=None):
    # Generate noise
    noise = torch.randn(batch_size, nz, 1, 1, device=device)

    # Generate one-hot labels in order from 0 to n_classes-1
    labels = torch.arange(n_classes).repeat_interleave(samples_per_class).to(device)
    one_hot_labels = torch.nn.functional.one_hot(labels, num_classes=n_classes).float()

    return noise, one_hot_labels

def weights_initialization_gen_xavier(m):
    if isinstance(m, nn.ConvTranspose2d) or isinstance(m, nn.Conv2d):
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Linear):  # For the embedding layer
        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

def weights_initialization_gen_ortho(m):
    if isinstance(m, nn.ConvTranspose2d) or isinstance(m, nn.Conv2d):
        nn.init.orthogonal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Linear):  # For the embedding layer
        nn.init.orthogonal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

def weights_initialization_gen_normal(m):
    if isinstance(m, nn.ConvTranspose2d) or isinstance(m, nn.Conv2d):
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Linear):  # For the embedding layer
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

def weights_initialization_gen_uniform(m):
    if isinstance(m, nn.ConvTranspose2d) or isinstance(m, nn.Conv2d):
        nn.init.uniform_(m.weight, -0.08, 0.08)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Linear):  # For the embedding layer
        nn.init.uniform_(m.weight, -0.08, 0.08)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

def weights_initialization_gen_zero(m):
    if isinstance(m, nn.ConvTranspose2d) or isinstance(m, nn.Conv2d):
        nn.init.constant_(m.weight, 0)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 0)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Linear):  # For the embedding layer
        nn.init.constant_(m.weight, 0)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

def weights_initialization_gen_small(m, scale=1):
    if isinstance(m, nn.ConvTranspose2d) or isinstance(m, nn.Conv2d):
        nn.init.constant_(m.weight, scale)
        if m.bias is not None:
            nn.init.constant_(m.bias, scale)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, scale)
        nn.init.constant_(m.bias, scale)
    elif isinstance(m, nn.Linear):  # For the embedding layer
        nn.init.constant_(m.weight, scale)
        if m.bias is not None:
            nn.init.constant_(m.bias, scale)

def weights_initialization_gen_custom(m):
    if isinstance(m, nn.ConvTranspose2d):
        # Xavier initialization for ConvTranspose2d layers
        nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.BatchNorm2d):
        # Constant initialization for BatchNorm2d layers
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Linear):
        # Orthogonal initialization for Linear (embedding) layers
        nn.init.orthogonal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


def quantization_constraint(images, num_levels=256):
    # Scale from [-1, 1] to [0, 1]
    images = (images + 1) / 2.0
    # Scale from [0, 1] to [0, 255]
    images = images * 255.0
    quantized_images = torch.round(images * (num_levels - 1)) / (num_levels - 1)
    return torch.mean((images - quantized_images) ** 2)

features0=[]
def hook_function0(module, input, output):
    # This function saves the output of the layer to the global list 'features0'
    features0.clear()
    features0.append(output)

features1=[]
def hook_function1(module, input, output):
    # This function saves the output of the layer to the global list 'features1'
    features1.clear()
    features1.append(output)