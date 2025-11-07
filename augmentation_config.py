#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Configuration Settings for Metallographic Image Augmentation

This file contains default configuration parameters for the augmentation process.
It can be imported and used by other scripts to maintain consistent settings.
"""

# General augmentation settings
GENERAL_AUGMENTATION = {
    # Number of augmented images to generate per original image
    "augmentation_factor": 5,
    
    # Whether to copy original images to output directories
    "preserve_originals": True,
    
    # Random seed for reproducibility
    "random_seed": 42,
    
    # Output directory for augmented dataset
    "output_dir": "dataset_augmented",
    
    # Probability of applying each transformation
    "transform_probability": 0.7
}

# Grayscale enhancement settings
GRAYSCALE_ENHANCEMENT = {
    # Number of enhanced images to generate per original image
    "enhancement_factor": 5,
    
    # Whether to copy original images to output directories
    "preserve_originals": True,
    
    # Random seed for reproducibility
    "random_seed": 42,
    
    # Output directory for enhanced dataset
    "output_dir": "dataset_enhanced",
    
    # Contrast adjustment parameters
    "contrast": {
        "alpha_range": (1.2, 2.5),  # Contrast multiplier
        "beta_range": (5, 30)  # Brightness adjustment
    },
    
    # CLAHE parameters
    "clahe": {
        "clip_limit_range": (1.0, 3.0),
        "tile_grid_size": (8, 8)
    },
    
    # Gamma correction parameters
    "gamma": {
        "gamma_range": (0.7, 1.5)
    },
    
    # Bilateral filter parameters
    "bilateral": {
        "d_range": (7, 11),  # Diameter of each pixel neighborhood
        "sigma_range": (50, 100)  # Filter sigma
    },
    
    # Unsharp mask parameters
    "unsharp_mask": {
        "kernel_size_range": (3, 7),
        "sigma_range": (0.8, 1.5),
        "amount_range": (0.8, 1.8)
    }
}

# Combined augmentation settings
COMBINED_AUGMENTATION = {
    # Target number of images per class
    "target_per_class": {
        "train": 4000,  # Target number of training images per class
        "val": 360,     # Target number of validation images per class
        "test": 360     # Target number of test images per class
    },
    
    # Class balancing: whether to try to balance classes by generating
    # more augmentations for underrepresented classes
    "balance_classes": True,
    
    # Maximum augmentation factor (to prevent excessive augmentation)
    "max_augmentation_factor": 10,
    
    # Output directory for combined dataset
    "output_dir": "dataset_combined"
}

# Training parameters optimized for augmented dataset
TRAINING_PARAMS = {
    "batch_size": 64,
    "learning_rate": 0.001,
    "momentum": 0.9,
    "weight_decay": 0.0005,
    "epochs": 50,
    "early_stopping_patience": 10,
    "scheduler_step_size": 10,
    "scheduler_gamma": 0.1
}

# Image normalization parameters (for training)
NORMALIZATION_PARAMS = {
    "mean": [0.485, 0.456, 0.406],  # ImageNet mean
    "std": [0.229, 0.224, 0.225]     # ImageNet std
}

# Class names and their indices
CLASS_MAPPING = {
    '铁素体': 0,  # Ferrite
    '珠光体': 1,  # Pearlite
    '渗碳体': 2,  # Cementite
    '奥氏体': 3,  # Austenite
    '马氏体': 4,  # Martensite
    '贝氏体': 5,  # Bainite
    '托氏体': 6,  # Troostite
    '索氏体': 7   # Sorbite
} 