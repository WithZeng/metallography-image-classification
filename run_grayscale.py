#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run Grayscale Enhancement for All Datasets

This script runs the grayscale enhancement process on train, validation, and test splits.
It creates enhanced grayscale versions of the metallographic images.

Usage:
    python run_grayscale.py [--enhancement_factor N] [--preserve_originals]
"""

import os
import argparse
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Run grayscale enhancement for all dataset splits')
    parser.add_argument('--enhancement_factor', type=int, default=5,
                        help='Number of enhanced images per original (default: 5)')
    parser.add_argument('--preserve_originals', action='store_true',
                        help='Copy original images to output directories')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--output_dir', type=str, default='dataset_enhanced',
                        help='Base directory for enhanced dataset')
    return parser.parse_args()


def run_enhancement(split: str, args) -> bool:
    """
    Run grayscale enhancement script for a specific dataset split.
    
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
        'python', 'enhance_grayscale.py',
        '--input_dir', input_dir,
        '--output_dir', output_dir,
        '--enhancement_factor', str(args.enhancement_factor),
        '--random_seed', str(args.random_seed)
    ]
    
    if args.preserve_originals:
        cmd.append('--preserve_originals')
    
    # Print command
    print(f"\nRunning grayscale enhancement for {split} split:")
    print(' '.join(cmd))
    
    # Run command
    try:
        result = subprocess.run(cmd, check=True)
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"Error running grayscale enhancement for {split}: {e}")
        return False


def copy_stats_file() -> None:
    """Copy dataset statistics file to the enhanced dataset directory."""
    if os.path.exists('dataset/stats.txt'):
        os.makedirs('dataset_enhanced', exist_ok=True)
        with open('dataset/stats.txt', 'r', encoding='utf-8') as src, \
             open('dataset_enhanced/original_stats.txt', 'w', encoding='utf-8') as dst:
            dst.write(src.read())
        print("Copied original stats file to dataset_enhanced/original_stats.txt")


def main() -> None:
    """Main function."""
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"=== Running Grayscale Enhancement ===")
    print(f"Enhancement factor: {args.enhancement_factor}")
    print(f"Preserve originals: {args.preserve_originals}")
    print(f"Output directory: {args.output_dir}")
    
    # Copy stats file
    copy_stats_file()
    
    # Run enhancement for each split
    splits = ['train', 'val', 'test']
    results = {}
    
    for split in splits:
        print(f"\n=== Processing {split} split ===")
        success = run_enhancement(split, args)
        results[split] = success
    
    # Print summary
    print("\n=== Enhancement Summary ===")
    for split, success in results.items():
        status = "Success" if success else "Failed/Skipped"
        print(f"{split}: {status}")


if __name__ == "__main__":
    main() 