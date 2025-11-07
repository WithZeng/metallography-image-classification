#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Grayscale Enhancement for Metallographic Structure Images

This script applies specialized grayscale enhancement techniques:
1. Grayscale conversion
2. Contrast adjustment
3. Histogram equalization
4. Adaptive histogram equalization
5. Gamma correction
6. Thresholding
7. Median filtering
8. Bilateral filtering
9. Unsharp masking

Usage:
    python enhance_grayscale.py --input_dir dataset/train --output_dir dataset/enhanced_train
"""

import os
import cv2
import numpy as np
import argparse
from tqdm import tqdm
from typing import List, Tuple, Optional
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Enhance grayscale metallographic structure images')
    parser.add_argument('--input_dir', type=str, required=True, 
                        help='Input directory with original images')
    parser.add_argument('--output_dir', type=str, required=True, 
                        help='Output directory for enhanced images')
    parser.add_argument('--enhancement_factor', type=int, default=5,
                        help='Number of enhanced images to generate per original image')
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


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert image to grayscale.
    
    Args:
        image: Input image
        
    Returns:
        Grayscale image
    """
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        return image


def adjust_contrast(image: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """
    Adjust image contrast using alpha and beta parameters.
    
    Args:
        image: Input grayscale image
        alpha: Contrast control (1.0-3.0)
        beta: Brightness control (0-100)
        
    Returns:
        Contrast-adjusted image
    """
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def apply_histogram_equalization(image: np.ndarray) -> np.ndarray:
    """
    Apply histogram equalization to improve contrast.
    
    Args:
        image: Input grayscale image
        
    Returns:
        Equalized image
    """
    return cv2.equalizeHist(image)


def apply_adaptive_equalization(image: np.ndarray, clip_limit: float = 2.0, 
                               tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).
    
    Args:
        image: Input grayscale image
        clip_limit: Contrast limit
        tile_grid_size: Size of grid for histogram equalization
        
    Returns:
        Enhanced image
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(image)


def adjust_gamma(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """
    Adjust gamma correction.
    
    Args:
        image: Input grayscale image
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


def apply_thresholding(image: np.ndarray, threshold_type: str) -> np.ndarray:
    """
    Apply thresholding to image.
    
    Args:
        image: Input grayscale image
        threshold_type: Type of thresholding ('binary', 'otsu', 'adaptive')
        
    Returns:
        Thresholded image
    """
    if threshold_type == 'binary':
        # Simple binary threshold
        _, thresh = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
        return thresh
    elif threshold_type == 'otsu':
        # Otsu's thresholding
        _, thresh = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh
    elif threshold_type == 'adaptive':
        # Adaptive thresholding
        return cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
    else:
        return image


def apply_median_filter(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Apply median filtering to remove noise.
    
    Args:
        image: Input grayscale image
        kernel_size: Size of kernel
        
    Returns:
        Filtered image
    """
    return cv2.medianBlur(image, kernel_size)


def apply_bilateral_filter(image: np.ndarray, d: int = 9, 
                          sigma_color: float = 75, sigma_space: float = 75) -> np.ndarray:
    """
    Apply bilateral filtering to smooth while preserving edges.
    
    Args:
        image: Input grayscale image
        d: Diameter of each pixel neighborhood
        sigma_color: Filter sigma in color space
        sigma_space: Filter sigma in coordinate space
        
    Returns:
        Filtered image
    """
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


def apply_unsharp_mask(image: np.ndarray, kernel_size: int = 5, 
                      sigma: float = 1.0, amount: float = 1.5, threshold: int = 0) -> np.ndarray:
    """
    Apply unsharp masking to sharpen image.
    
    Args:
        image: Input grayscale image
        kernel_size: Size of Gaussian blur kernel
        sigma: Sigma of Gaussian blur
        amount: How much to enhance edges
        threshold: Threshold to determine if edge needs to be sharpened
        
    Returns:
        Sharpened image
    """
    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
    sharpened = float(amount + 1) * image - float(amount) * blurred
    sharpened = np.maximum(sharpened, np.zeros(sharpened.shape))
    sharpened = np.minimum(sharpened, 255 * np.ones(sharpened.shape))
    sharpened = sharpened.round().astype(np.uint8)
    
    if threshold > 0:
        low_contrast_mask = np.absolute(image - blurred) < threshold
        np.copyto(sharpened, image, where=low_contrast_mask)
    
    return sharpened


def enhance_grayscale(image: np.ndarray, enhancement_id: int) -> np.ndarray:
    """
    Apply various grayscale enhancements based on enhancement ID.
    
    Args:
        image: Input image
        enhancement_id: ID determining which enhancement to apply
        
    Returns:
        Enhanced image
    """
    # Make a copy to avoid modifying the original
    enhanced = image.copy()
    
    # Convert to grayscale if color image
    if len(enhanced.shape) == 3:
        enhanced = convert_to_grayscale(enhanced)
    
    # Apply different enhancements based on ID
    if enhancement_id % 9 == 0:
        # Contrast adjustment
        alpha = np.random.uniform(1.2, 2.0)
        beta = np.random.uniform(5, 30)
        enhanced = adjust_contrast(enhanced, alpha, beta)
    elif enhancement_id % 9 == 1:
        # Histogram equalization
        enhanced = apply_histogram_equalization(enhanced)
    elif enhancement_id % 9 == 2:
        # Adaptive histogram equalization (CLAHE)
        clip_limit = np.random.uniform(1.0, 3.0)
        enhanced = apply_adaptive_equalization(enhanced, clip_limit)
    elif enhancement_id % 9 == 3:
        # Gamma correction
        gamma = np.random.uniform(0.7, 1.5)
        enhanced = adjust_gamma(enhanced, gamma)
    elif enhancement_id % 9 == 4:
        # Thresholding
        threshold_type = np.random.choice(['binary', 'otsu', 'adaptive'])
        enhanced = apply_thresholding(enhanced, threshold_type)
    elif enhancement_id % 9 == 5:
        # Median filtering
        kernel_size = np.random.choice([3, 5, 7])
        enhanced = apply_median_filter(enhanced, kernel_size)
    elif enhancement_id % 9 == 6:
        # Bilateral filtering
        d = np.random.choice([7, 9, 11])
        sigma = np.random.uniform(50, 100)
        enhanced = apply_bilateral_filter(enhanced, d, sigma, sigma)
    elif enhancement_id % 9 == 7:
        # Unsharp masking
        kernel_size = np.random.choice([3, 5, 7])
        sigma = np.random.uniform(0.8, 1.5)
        amount = np.random.uniform(0.8, 1.8)
        enhanced = apply_unsharp_mask(enhanced, kernel_size, sigma, amount)
    else:
        # Combined techniques (CLAHE + gamma + bilateral)
        clip_limit = np.random.uniform(1.0, 2.5)
        gamma = np.random.uniform(0.8, 1.2)
        enhanced = apply_adaptive_equalization(enhanced, clip_limit)
        enhanced = adjust_gamma(enhanced, gamma)
        enhanced = apply_bilateral_filter(enhanced, 9, 75, 75)
    
    return enhanced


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


def process_class(class_name: str, class_info: dict, enhancement_factor: int, 
                 preserve_originals: bool) -> int:
    """
    Process all images in a class directory.
    
    Args:
        class_name: Name of class
        class_info: Dictionary with class path information
        enhancement_factor: Number of enhancements per image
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
        
        # Generate enhanced images
        for i in range(enhancement_factor):
            # Generate enhanced image
            enhanced = enhance_grayscale(image, i)
            
            # Create new filename
            base_name, ext = os.path.splitext(img_file)
            output_file = f"{base_name}_enh{i}{ext}"
            output_path = os.path.join(output_dir, output_file)
            
            # Save enhanced image
            cv2.imwrite(output_path, enhanced)
            count += 1
    
    return count


def main():
    args = parse_args()
    
    # Set random seed for reproducibility
    np.random.seed(args.random_seed)
    
    # Setup directories
    class_mapping = setup_directories(args.input_dir, args.output_dir)
    
    print(f"Processing images from {args.input_dir}")
    print(f"Enhancement factor: {args.enhancement_factor}")
    
    # Process each class
    total_count = 0
    for class_name, class_info in class_mapping.items():
        class_count = process_class(
            class_name, 
            class_info, 
            args.enhancement_factor, 
            args.preserve_originals
        )
        total_count += class_count
        print(f"Generated {class_count} images for class '{class_name}'")
    
    print(f"Total enhanced images generated: {total_count}")


if __name__ == "__main__":
    main() 