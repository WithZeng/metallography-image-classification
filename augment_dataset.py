#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Data Augmentation for Metallographic Structure Images

This script augments the dataset with multiple transformations:
1. Brightness adjustment
2. Contrast enhancement
3. Sharpness adjustment
4. Noise addition
5. Image filtering
6. Histogram equalization
7. CLAHE (Contrast Limited Adaptive Histogram Equalization)
8. Gamma correction
9. Random rotation

Usage:
    python augment_dataset.py --input_dir dataset/train --output_dir dataset/augmented_train
"""

import os
import cv2
import numpy as np
import argparse
from tqdm import tqdm
from typing import List, Tuple, Optional
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Augment metallographic structure images')
    parser.add_argument('--input_dir', type=str, required=True, 
                        help='Input directory with original images')
    parser.add_argument('--output_dir', type=str, required=True, 
                        help='Output directory for augmented images')
    parser.add_argument('--augmentation_factor', type=int, default=5,
                        help='Number of augmented images to generate per original image')
    parser.add_argument('--preserve_originals', action='store_true',
                        help='Copy original images to output directory')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='Random seed for reproducibility')
    return parser.parse_args()


def setup_directories(input_dir: str, output_dir: str) -> dict:
    """
    Create output directories and build class mapping.
    
    Args:
        input_dir: Input directory path
        output_dir: Output directory path
        
    Returns:
        Dictionary with class mappings
    """
    # Get all class directories
    class_dirs = [d for d in os.listdir(input_dir) 
                  if os.path.isdir(os.path.join(input_dir, d))]
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Create class directories in output
    class_mapping = {}
    for class_dir in class_dirs:
        input_class_path = os.path.join(input_dir, class_dir)
        output_class_path = os.path.join(output_dir, class_dir)
        os.makedirs(output_class_path, exist_ok=True)
        class_mapping[class_dir] = {
            'input_path': input_class_path,
            'output_path': output_class_path
        }
    
    return class_mapping


def adjust_brightness(image: np.ndarray, factor: float) -> np.ndarray:
    """
    Adjust image brightness.
    
    Args:
        image: Input image
        factor: Brightness factor (0.5-1.5)
        
    Returns:
        Brightness-adjusted image
    """
    pil_image = Image.fromarray(image)
    enhancer = ImageEnhance.Brightness(pil_image)
    return np.array(enhancer.enhance(factor))


def adjust_contrast(image: np.ndarray, factor: float) -> np.ndarray:
    """
    Adjust image contrast.
    
    Args:
        image: Input image
        factor: Contrast factor (0.5-2.0)
        
    Returns:
        Contrast-adjusted image
    """
    pil_image = Image.fromarray(image)
    enhancer = ImageEnhance.Contrast(pil_image)
    return np.array(enhancer.enhance(factor))


def adjust_sharpness(image: np.ndarray, factor: float) -> np.ndarray:
    """
    Adjust image sharpness.
    
    Args:
        image: Input image
        factor: Sharpness factor (0.0-2.0)
        
    Returns:
        Sharpness-adjusted image
    """
    pil_image = Image.fromarray(image)
    enhancer = ImageEnhance.Sharpness(pil_image)
    return np.array(enhancer.enhance(factor))


def add_noise(image: np.ndarray, noise_type: str = 'gaussian', 
              mean: float = 0, std: float = 25) -> np.ndarray:
    """
    Add noise to image.
    
    Args:
        image: Input image
        noise_type: Type of noise ('gaussian', 'salt_pepper')
        mean: Mean for Gaussian noise
        std: Standard deviation for Gaussian noise
        
    Returns:
        Noisy image
    """
    image_copy = image.copy()
    
    if noise_type == 'gaussian':
        noise = np.random.normal(mean, std, image.shape).astype(np.uint8)
        noisy_image = cv2.add(image_copy, noise)
        return noisy_image
        
    elif noise_type == 'salt_pepper':
        # Salt and pepper noise
        s_vs_p = 0.5  # Ratio of salt vs. pepper
        amount = 0.05  # Overall proportion affected
        
        # Salt (white) noise
        num_salt = np.ceil(amount * image.size * s_vs_p)
        coords = [np.random.randint(0, i - 1, int(num_salt))
                  for i in image.shape]
        image_copy[tuple(coords)] = 255
        
        # Pepper (black) noise
        num_pepper = np.ceil(amount * image.size * (1. - s_vs_p))
        coords = [np.random.randint(0, i - 1, int(num_pepper))
                  for i in image.shape]
        image_copy[tuple(coords)] = 0
        
        return image_copy
    
    return image_copy


def apply_filter(image: np.ndarray, filter_type: str) -> np.ndarray:
    """
    Apply image filter.
    
    Args:
        image: Input image
        filter_type: Type of filter ('blur', 'median', 'gaussian', 'bilateral')
        
    Returns:
        Filtered image
    """
    if filter_type == 'blur':
        return cv2.blur(image, (5, 5))
    elif filter_type == 'median':
        return cv2.medianBlur(image, 5)
    elif filter_type == 'gaussian':
        return cv2.GaussianBlur(image, (5, 5), 0)
    elif filter_type == 'bilateral':
        return cv2.bilateralFilter(image, 9, 75, 75)
    else:
        return image


def equalize_histogram(image: np.ndarray) -> np.ndarray:
    """
    Apply histogram equalization.
    
    Args:
        image: Input image
        
    Returns:
        Equalized image
    """
    if len(image.shape) == 3:  # Color image
        img_yuv = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
        img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
        return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)
    else:  # Grayscale image
        return cv2.equalizeHist(image)


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, 
                tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).
    
    Args:
        image: Input image
        clip_limit: Contrast limit
        tile_grid_size: Size of grid for histogram equalization
        
    Returns:
        CLAHE-enhanced image
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    
    if len(image.shape) == 3:  # Color image
        img_lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        img_lab[:,:,0] = clahe.apply(img_lab[:,:,0])
        return cv2.cvtColor(img_lab, cv2.COLOR_LAB2RGB)
    else:  # Grayscale image
        return clahe.apply(image)


def adjust_gamma(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """
    Adjust gamma correction.
    
    Args:
        image: Input image
        gamma: Gamma value
        
    Returns:
        Gamma-corrected image
    """
    # Build lookup table mapping pixel values [0, 255] to adjusted values
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255
                      for i in np.arange(0, 256)]).astype("uint8")
    
    # Apply gamma correction using the lookup table
    return cv2.LUT(image, table)


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """
    Rotate image.
    
    Args:
        image: Input image
        angle: Rotation angle in degrees
        
    Returns:
        Rotated image
    """
    height, width = image.shape[:2]
    center = (width / 2, height / 2)
    
    # Get rotation matrix
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # Apply affine transformation
    rotated = cv2.warpAffine(image, rotation_matrix, (width, height),
                             flags=cv2.INTER_LINEAR)
    
    return rotated


def augment_image(image: np.ndarray, augmentation_id: int) -> np.ndarray:
    """
    Apply various augmentations to image based on augmentation ID.
    
    Args:
        image: Input image
        augmentation_id: ID determining which augmentation to apply
        
    Returns:
        Augmented image
    """
    # Make a copy to avoid modifying the original
    augmented = image.copy()
    
    # Apply different augmentations based on ID
    if augmentation_id % 9 == 0:
        # Brightness adjustment
        factor = np.random.uniform(0.7, 1.3)
        augmented = adjust_brightness(augmented, factor)
    elif augmentation_id % 9 == 1:
        # Contrast adjustment
        factor = np.random.uniform(0.8, 1.5)
        augmented = adjust_contrast(augmented, factor)
    elif augmentation_id % 9 == 2:
        # Sharpness adjustment
        factor = np.random.uniform(0.5, 2.0)
        augmented = adjust_sharpness(augmented, factor)
    elif augmentation_id % 9 == 3:
        # Noise addition
        noise_type = np.random.choice(['gaussian', 'salt_pepper'])
        augmented = add_noise(augmented, noise_type)
    elif augmentation_id % 9 == 4:
        # Filter application
        filter_type = np.random.choice(['blur', 'median', 'gaussian', 'bilateral'])
        augmented = apply_filter(augmented, filter_type)
    elif augmentation_id % 9 == 5:
        # Histogram equalization
        augmented = equalize_histogram(augmented)
    elif augmentation_id % 9 == 6:
        # CLAHE
        clip_limit = np.random.uniform(1.0, 3.0)
        augmented = apply_clahe(augmented, clip_limit)
    elif augmentation_id % 9 == 7:
        # Gamma correction
        gamma = np.random.uniform(0.7, 1.5)
        augmented = adjust_gamma(augmented, gamma)
    else:
        # Rotation
        angle = np.random.uniform(-15, 15)
        augmented = rotate_image(augmented, angle)
    
    return augmented


def load_image(path: str) -> Optional[np.ndarray]:
    """
    Load image from path.
    
    Args:
        path: Path to image file
        
    Returns:
        Image as numpy array or None if loading failed
    """
    try:
        image = cv2.imread(path)
        if image is None:
            return None
        # Convert BGR to RGB
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return None


def process_class(class_name: str, class_info: dict, augmentation_factor: int, 
                 preserve_originals: bool) -> int:
    """
    Process all images in a class directory.
    
    Args:
        class_name: Name of class
        class_info: Dictionary with class path information
        augmentation_factor: Number of augmentations per image
        preserve_originals: Whether to copy originals
        
    Returns:
        Count of generated images
    """
    input_dir = class_info['input_path']
    output_dir = class_info['output_path']
    
    image_files = [f for f in os.listdir(input_dir) 
                  if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    
    count = 0
    
    for img_file in tqdm(image_files, desc=f"Processing {class_name}", leave=False):
        input_path = os.path.join(input_dir, img_file)
        image = load_image(input_path)
        
        if image is None:
            continue
            
        # Copy original if requested
        if preserve_originals:
            output_path = os.path.join(output_dir, img_file)
            cv2.imwrite(output_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            count += 1
        
        # Generate augmented images
        for i in range(augmentation_factor):
            # Generate augmented image
            augmented = augment_image(image, i)
            
            # Create new filename
            base_name, ext = os.path.splitext(img_file)
            output_file = f"{base_name}_aug{i}{ext}"
            output_path = os.path.join(output_dir, output_file)
            
            # Save augmented image
            cv2.imwrite(output_path, cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR))
            count += 1
    
    return count


def main():
    args = parse_args()
    
    # Set random seed for reproducibility
    np.random.seed(args.random_seed)
    
    # Setup directories
    class_mapping = setup_directories(args.input_dir, args.output_dir)
    
    print(f"Processing images from {args.input_dir}")
    print(f"Augmentation factor: {args.augmentation_factor}")
    
    # Process each class
    total_count = 0
    for class_name, class_info in class_mapping.items():
        class_count = process_class(
            class_name, 
            class_info, 
            args.augmentation_factor, 
            args.preserve_originals
        )
        total_count += class_count
        print(f"Generated {class_count} images for class '{class_name}'")
    
    print(f"Total augmented images generated: {total_count}")


if __name__ == "__main__":
    main() 