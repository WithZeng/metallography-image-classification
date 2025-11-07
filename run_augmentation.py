#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run Data Augmentation for All Datasets

This script runs the data augmentation process on train, validation, and test splits.
It creates a comprehensive dataset with multiple augmentation techniques.

Usage:
    python run_augmentation.py [--augmentation_factor N] [--preserve_originals]
"""

import os
import argparse
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Run data augmentation for all dataset splits')
    parser.add_argument('--augmentation_factor', type=int, default=5,
                        help='Number of augmented images per original (default: 5)')
    parser.add_argument('--preserve_originals', action='store_true',
                        help='Copy original images to output directories')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--output_dir', type=str, default='dataset_augmented',
                        help='Base directory for augmented dataset')
    return parser.parse_args()


def run_augmentation(split: str, args) -> bool:
    """
    Run augmentation script for a specific dataset split.
    
    Args:
        split: Dataset split ('train', 'val', or 'test')
        args: Command line arguments
        
    Returns:
        True if successful, False otherwise
    """
    input_dir = os.path.join('dataset', split)
    output_dir = os.path.join(args.output_dir, split)
    
    # Skip if input directory doesn't exist
    if not os.path.exists(input_dir):
        print(f"Warning: Input directory {input_dir} not found, skipping...")
        return False
    
    # Create command
    cmd = [
        'python', 'augment_dataset.py',
        '--input_dir', input_dir,
        '--output_dir', output_dir,
        '--augmentation_factor', str(args.augmentation_factor),
        '--random_seed', str(args.random_seed)
    ]
    
    if args.preserve_originals:
        cmd.append('--preserve_originals')
    
    # Print command
    print(f"\nRunning augmentation for {split} split:")
    print(' '.join(cmd))
    
    # Run command
    try:
        result = subprocess.run(cmd, check=True)
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"Error running augmentation for {split}: {e}")
        return False


def copy_stats_file() -> None:
    """Copy dataset statistics file to the augmented dataset directory."""
    if os.path.exists('dataset/stats.txt'):
        os.makedirs('dataset_augmented', exist_ok=True)
        with open('dataset/stats.txt', 'r', encoding='utf-8') as src, \
             open('dataset_augmented/original_stats.txt', 'w', encoding='utf-8') as dst:
            dst.write(src.read())
        print("Copied original stats file to dataset_augmented/original_stats.txt")


def main() -> None:
    """Main function."""
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"=== Running Data Augmentation ===")
    print(f"Augmentation factor: {args.augmentation_factor}")
    print(f"Preserve originals: {args.preserve_originals}")
    print(f"Output directory: {args.output_dir}")
    
    # Copy stats file
    copy_stats_file()
    
    # Run augmentation for each split
    splits = ['train', 'val', 'test']
    results = {}
    
    for split in splits:
        print(f"\n=== Processing {split} split ===")
        success = run_augmentation(split, args)
        results[split] = success
    
    # Print summary
    print("\n=== Augmentation Summary ===")
    for split, success in results.items():
        status = "Success" if success else "Failed/Skipped"
        print(f"{split}: {status}")


if __name__ == "__main__":
    main() 