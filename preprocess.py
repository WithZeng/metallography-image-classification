#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import cv2
import numpy as np
import argparse
import shutil
from tqdm import tqdm
from typing import List, Tuple, Dict, Optional
from sklearn.model_selection import train_test_split
from PIL import Image


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for preprocessing script."""
    parser = argparse.ArgumentParser(description='Preprocess metallographic images for classification')
    parser.add_argument('--input', type=str, default='raw', help='Input directory with original images')
    parser.add_argument('--output', type=str, default='dataset', help='Output directory for processed images')
    parser.add_argument('--patch', type=int, default=128, help='Patch size for sliding window (default: 128)')
    parser.add_argument('--stride', type=int, default=None, help='Stride for sliding window, defaults to patch_size/2')
    parser.add_argument('--val_ratio', type=float, default=0.15, help='Validation set ratio (default: 0.15)')
    parser.add_argument('--test_ratio', type=float, default=0.15, help='Test set ratio (default: 0.15)')
    parser.add_argument('--min_std', type=float, default=2, help='Minimum standard deviation for patch filtering (default: 2)')
    parser.add_argument('--max_mean', type=float, default=245, help='Maximum mean value for patch filtering (default: 245)')
    parser.add_argument('--debug', action='store_true', help='Print debug information')
    parser.add_argument('--clean', action='store_true', help='Clean output directory before processing')
    parser.add_argument('--no_filter', action='store_true', help='Disable patch filtering (keep all patches)')
    return parser.parse_args()


def create_dirs(output_dir: str, clean: bool = False) -> None:
    """
    Create directory structure for output.
    
    Args:
        output_dir: Root output directory
        clean: Whether to clean output directory first
    """
    # Create main directories
    for subset in ['train', 'val', 'test']:
        subset_dir = os.path.join(output_dir, subset)
        if clean and os.path.exists(subset_dir):
            shutil.rmtree(subset_dir)
        os.makedirs(subset_dir, exist_ok=True)


def create_class_dirs(output_dir: str, class_names: List[str]) -> None:
    """
    Create class subdirectories in each of train, val, test directories.
    
    Args:
        output_dir: Root output directory
        class_names: List of class names
    """
    for subset in ['train', 'val', 'test']:
        subset_dir = os.path.join(output_dir, subset)
        for class_name in class_names:
            class_dir = os.path.join(subset_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)


def load_image(img_path: str, debug: bool = False) -> Optional[np.ndarray]:
    """
    Load an image safely handling any exceptions using PIL library.
    
    Args:
        img_path: Path to image file
        debug: Whether to print debug information
        
    Returns:
        Image as numpy array or None if loading failed
    """
    try:
        # Try using PIL to read the image
        img_pil = Image.open(img_path).convert('RGB')
        img_np = np.array(img_pil)
        
        if debug:
            print(f"Successfully loaded image {img_path} with PIL")
            print(f"Image shape: {img_np.shape}")
            
        return img_np
    except Exception as e:
        if debug:
            print(f"Error loading image with PIL {img_path}: {e}")
        
        # Fallback to OpenCV
        try:
            img = cv2.imread(img_path)
            if img is None:
                if debug:
                    print(f"Warning: Failed to load image {img_path} with OpenCV")
                return None
            
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return img
        except Exception as e:
            if debug:
                print(f"Error loading image with OpenCV {img_path}: {e}")
            return None


def resize_image(img: np.ndarray, max_size: int = 1024) -> np.ndarray:
    """
    Resize image to have max dimension of max_size.
    
    Args:
        img: Input image
        max_size: Maximum dimension size
        
    Returns:
        Resized image
    """
    height, width = img.shape[:2]
    if max(height, width) <= max_size:
        return img
        
    if height > width:
        new_height = max_size
        new_width = int(width * (max_size / height))
    else:
        new_width = max_size
        new_height = int(height * (max_size / width))
        
    return cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)


def extract_patches(img: np.ndarray, 
                   patch_size: int, 
                   stride: Optional[int] = None,
                   min_std: float = 5.0,
                   max_mean: float = 245.0,
                   debug: bool = False,
                   no_filter: bool = False) -> List[Tuple[np.ndarray, int, int]]:
    """
    Extract patches from image using sliding window.
    
    Args:
        img: Input image
        patch_size: Size of patches to extract
        stride: Stride for sliding window (default: patch_size/2)
        min_std: Minimum standard deviation for patch filtering
        max_mean: Maximum mean value for patch filtering
        debug: Whether to print debug information
        no_filter: Whether to disable patch filtering
        
    Returns:
        List of tuples (patch, x, y) where x,y are the top-left coordinates
    """
    if stride is None:
        stride = patch_size // 2
        
    height, width = img.shape[:2]
    patches = []
    
    for y in range(0, height - patch_size + 1, stride):
        for x in range(0, width - patch_size + 1, stride):
            patch = img[y:y + patch_size, x:x + patch_size]
            
            # Skip filtering if requested
            if no_filter:
                patches.append((patch, x, y))
                continue
                
            # Convert to grayscale for filtering
            if patch.shape[-1] == 3:
                gray_patch = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
            else:
                gray_patch = patch
                
            # Filter patches with low variance (background) or too bright (overexposed)
            std = np.std(gray_patch)
            mean = np.mean(gray_patch)
            
            if std >= min_std and mean <= max_mean:
                patches.append((patch, x, y))
            elif debug and len(patches) < 3:  # Only show a few skipped patches to avoid spam
                print(f"Skipped patch at ({x},{y}): std={std:.2f}, mean={mean:.2f}")
                
    return patches


def process_image(img_path: str,
                 class_name: str,
                 patch_size: int,
                 stride: Optional[int] = None,
                 min_std: float = 5.0,
                 max_mean: float = 245.0,
                 debug: bool = False,
                 no_filter: bool = False) -> List[Tuple[np.ndarray, str]]:
    """
    Process a single image: load, resize, extract patches.
    
    Args:
        img_path: Path to image file
        class_name: Class name
        patch_size: Patch size
        stride: Stride for sliding window
        min_std: Minimum standard deviation for patch filtering
        max_mean: Maximum mean value for patch filtering
        debug: Whether to print debug information
        no_filter: Whether to disable patch filtering
        
    Returns:
        List of tuples (patch, patch_name)
    """
    img = load_image(img_path, debug)
    if img is None:
        return []
        
    # Resize image
    img = resize_image(img)
    
    # Extract filename without extension
    base_name = os.path.splitext(os.path.basename(img_path))[0]
    
    # Extract patches
    patches = extract_patches(img, patch_size, stride, min_std, max_mean, debug, no_filter)
    
    # Create patch names
    result = []
    for patch, x, y in patches:
        patch_name = f"{base_name}_{x}_{y}.png"
        result.append((patch, patch_name))
        
    if debug:
        print(f"Extracted {len(result)} patches from {img_path}")
        
    return result


def save_patch(patch: np.ndarray, 
              output_path: str,
              overwrite: bool = False) -> bool:
    """
    Save patch as image file using PIL.
    
    Args:
        patch: Patch image
        output_path: Output path
        overwrite: Whether to overwrite existing file
        
    Returns:
        True if file was saved, False otherwise
    """
    if os.path.exists(output_path) and not overwrite:
        return False
        
    try:
        # Save using PIL which handles Unicode paths better
        Image.fromarray(patch).save(output_path)
        return True
    except Exception as e:
        print(f"Error saving patch to {output_path}: {e}")
        
        # Fallback to OpenCV
        try:
            # Convert RGB to BGR for OpenCV
            if patch.shape[-1] == 3:
                patch = cv2.cvtColor(patch, cv2.COLOR_RGB2BGR)
                
            cv2.imwrite(output_path, patch)
            return True
        except Exception as e:
            print(f"Error saving patch with OpenCV to {output_path}: {e}")
            return False


def process_class_directory(class_dir: str, 
                           class_name: str,
                           output_dir: str,
                           patch_size: int,
                           stride: Optional[int] = None,
                           val_ratio: float = 0.15,
                           test_ratio: float = 0.15,
                           min_std: float = 5.0,
                           max_mean: float = 245.0,
                           debug: bool = False,
                           no_filter: bool = False) -> Tuple[int, int, int]:
    """
    Process all images in a class directory.
    
    Args:
        class_dir: Class directory
        class_name: Class name
        output_dir: Output directory
        patch_size: Patch size
        stride: Stride for sliding window
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        min_std: Minimum standard deviation for patch filtering
        max_mean: Maximum mean value for patch filtering
        debug: Whether to print debug information
        no_filter: Whether to disable patch filtering
        
    Returns:
        Tuple of (train_count, val_count, test_count)
    """
    all_patches = []
    
    # Find all image files in directory
    for file_name in os.listdir(class_dir):
        if file_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            img_path = os.path.join(class_dir, file_name)
            patches = process_image(img_path, class_name, patch_size, stride, min_std, max_mean, debug, no_filter)
            all_patches.extend(patches)
    
    if not all_patches:
        if debug:
            print(f"No valid patches extracted from {class_dir}")
        return 0, 0, 0
        
    # Split patches into train, val, test sets
    n_samples = len(all_patches)
    indices = np.arange(n_samples)
    
    # First split out test set
    train_val_idx, test_idx = train_test_split(
        indices, test_size=test_ratio, random_state=42
    )
    
    # Then split train_val into train and val
    if val_ratio > 0:
        val_ratio_adjusted = val_ratio / (1 - test_ratio)  # Adjust for the remaining percentage
        train_idx, val_idx = train_test_split(
            train_val_idx, test_size=val_ratio_adjusted, random_state=42
        )
    else:
        train_idx, val_idx = train_val_idx, []
    
    # Create class directories in each split
    train_dir = os.path.join(output_dir, 'train', class_name)
    val_dir = os.path.join(output_dir, 'val', class_name)
    test_dir = os.path.join(output_dir, 'test', class_name)
    
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    
    # Save patches to respective directories
    train_count = 0
    for idx in train_idx:
        patch, patch_name = all_patches[idx]
        output_path = os.path.join(train_dir, patch_name)
        if save_patch(patch, output_path):
            train_count += 1
    
    val_count = 0
    for idx in val_idx:
        patch, patch_name = all_patches[idx]
        output_path = os.path.join(val_dir, patch_name)
        if save_patch(patch, output_path):
            val_count += 1
    
    test_count = 0
    for idx in test_idx:
        patch, patch_name = all_patches[idx]
        output_path = os.path.join(test_dir, patch_name)
        if save_patch(patch, output_path):
            test_count += 1
    
    return train_count, val_count, test_count


def main() -> None:
    """Main function for image preprocessing."""
    args = parse_args()
    
    if args.stride is None:
        args.stride = args.patch // 2
    
    # Create output directory structure
    create_dirs(args.output, args.clean)
    
    # Process all class directories
    class_stats = {}
    input_dir = args.input
    
    if not os.path.exists(input_dir):
        print(f"Error: Input directory {input_dir} does not exist!")
        return
    
    class_dirs = [d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))]
    
    if not class_dirs:
        print(f"Error: No class directories found in {input_dir}!")
        return
    
    # Create class directories in each split
    create_class_dirs(args.output, class_dirs)
    
    print(f"Processing {len(class_dirs)} class directories...")
    
    total_train, total_val, total_test = 0, 0, 0
    
    with tqdm(total=len(class_dirs), desc="Processing classes") as pbar:
        for class_name in class_dirs:
            class_dir = os.path.join(input_dir, class_name)
            
            if args.debug:
                print(f"\nProcessing class: {class_name}")
                
            train_count, val_count, test_count = process_class_directory(
                class_dir=class_dir,
                class_name=class_name,
                output_dir=args.output,
                patch_size=args.patch,
                stride=args.stride,
                val_ratio=args.val_ratio,
                test_ratio=args.test_ratio,
                min_std=args.min_std,
                max_mean=args.max_mean,
                debug=args.debug,
                no_filter=args.no_filter
            )
            
            # Save statistics
            class_stats[class_name] = {
                'train': train_count,
                'val': val_count,
                'test': test_count,
                'total': train_count + val_count + test_count
            }
            
            total_train += train_count
            total_val += val_count
            total_test += test_count
            
            pbar.update(1)
    
    # Print statistics
    print("\nPreprocessing completed!")
    print("\nClass statistics:")
    print("-" * 60)
    print(f"{'Class':<15} | {'Train':>8} | {'Val':>8} | {'Test':>8} | {'Total':>8}")
    print("-" * 60)
    
    for class_name, stats in sorted(class_stats.items()):
        print(f"{class_name:<15} | {stats['train']:8d} | {stats['val']:8d} | {stats['test']:8d} | {stats['total']:8d}")
    
    print("-" * 60)
    print(f"{'Total':<15} | {total_train:8d} | {total_val:8d} | {total_test:8d} | {total_train + total_val + total_test:8d}")
    print("-" * 60)
    
    # Save statistics to file
    stats_path = os.path.join(args.output, 'stats.txt')
    try:
        with open(stats_path, 'w', encoding='utf-8') as f:
            f.write("Class statistics:\n")
            f.write("-" * 60 + "\n")
            f.write(f"{'Class':<15} | {'Train':>8} | {'Val':>8} | {'Test':>8} | {'Total':>8}\n")
            f.write("-" * 60 + "\n")
            
            for class_name, stats in sorted(class_stats.items()):
                f.write(f"{class_name:<15} | {stats['train']:8d} | {stats['val']:8d} | {stats['test']:8d} | {stats['total']:8d}\n")
            
            f.write("-" * 60 + "\n")
            f.write(f"{'Total':<15} | {total_train:8d} | {total_val:8d} | {total_test:8d} | {total_train + total_val + total_test:8d}\n")
    except Exception as e:
        print(f"Error saving statistics to {stats_path}: {e}")


if __name__ == '__main__':
    main() 