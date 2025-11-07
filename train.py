#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Metallographic Structure Classification using LeNet5 CNN
Based on original LeNet5V3.py
"""
import os
import argparse
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
# 设置支持中文的字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 如果没有SimHei字体，请安装黑体字体或微软雅黑字体
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号
from typing import Optional, List, Dict, Tuple, Any

# PyTorch imports
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import v2

# Constants
IMG_SIZE = (32, 32)  # Image size for model input
NUM_CLASSES = 8  # 8 types of metallographic structures
DATA_ROOT = './dataset'  # Default data root directory

# Class names in order (index corresponds to class number):
# 0: Ferrite (铁素体), 1: Pearlite (珠光体), 2: Cementite (渗碳体), 3: Austenite (奥氏体)
# 4: Martensite (马氏体), 5: Bainite (贝氏体), 6: Troostite (托氏体), 7: Sorbite (索氏体)

# Mapping Chinese directory names to class indices
CLASS_MAPPING = {
    '铁素体': 0,
    '珠光体': 1,
    '渗碳体': 2,
    '奥氏体': 3,
    '马氏体': 4,
    '贝氏体': 5,
    '托氏体': 6,
    '索氏体': 7
}

# Reverse mapping for inference
IDX_TO_CLASS = {v: k for k, v in CLASS_MAPPING.items()}


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for training."""
    parser = argparse.ArgumentParser(description='Train metallographic structure classifier')
    parser.add_argument('--data_root', type=str, default=DATA_ROOT,
                        help=f'Root directory for data (default: {DATA_ROOT})')
    parser.add_argument('--batch', type=int, default=8, help='Batch size (default: 8)')
    parser.add_argument('--epochs', type=int, default=30, help='Number of training epochs (default: 30)')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate (default: 0.01)')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum (default: 0.9)')
    parser.add_argument('--save_dir', type=str, default='./models', 
                        help='Directory to save models (default: ./models)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (default: cuda if available, else cpu)')
    parser.add_argument('--input_channels', type=int, default=3,
                        help='Number of input channels (default: 3 for RGB)')
    return parser.parse_args()


class MetallographicDataset(Dataset):
    """Dataset for metallographic structure images."""
    
    def __init__(self, root_dir: str, transform=None):
        """
        Initialize dataset.
        
        Args:
            root_dir: Path to image directory
            transform: Transform to apply to images
        """
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.class_to_idx = CLASS_MAPPING
        
        # Load all samples from directory structure
        for class_name in sorted(os.listdir(root_dir)):
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
                
            if class_name not in self.class_to_idx:
                print(f"Warning: Unknown class '{class_name}', skipping")
                continue
                
            class_idx = self.class_to_idx[class_name]
            
            # Get all image files in class directory
            for img_file in os.listdir(class_dir):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    img_path = os.path.join(class_dir, img_file)
                    self.samples.append((img_path, class_idx))
        
        print(f"Loaded {len(self.samples)} images from {len(self.class_to_idx)} classes in {root_dir}")
        
        # Print class distribution
        class_counts = {}
        for _, class_idx in self.samples:
            if class_idx not in class_counts:
                class_counts[class_idx] = 0
            class_counts[class_idx] += 1
        
        if class_counts:
            print("Class distribution:")
            for class_idx, count in sorted(class_counts.items()):
                class_name = [k for k, v in self.class_to_idx.items() if v == class_idx][0]
                print(f"{class_idx}: {class_name} - {count} images")

    def __len__(self) -> int:
        """Return the number of samples in dataset."""
        return len(self.samples)
        
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get item at specified index.
        
        Args:
            idx: Index of item to get
            
        Returns:
            Tuple of (image, label)
        """
        img_path, label = self.samples[idx]
        
        try:
            # Use PIL to read images which handles unicode filenames better
            image = Image.open(img_path).convert('RGB')
            
            if self.transform:
                image = self.transform(image)
                
            return image, label
            
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a default image and the label on error
            placeholder = torch.zeros((3, IMG_SIZE[0], IMG_SIZE[1]))
            return placeholder, label


class LeNet5(nn.Module):
    """Modified LeNet5 CNN model for metallographic structure classification."""
    
    def __init__(self, num_classes: int = NUM_CLASSES, input_channels: int = 3):
        """
        Initialize LeNet5 model.
        
        Args:
            num_classes: Number of output classes
            input_channels: Number of input channels (1 for grayscale, 3 for RGB)
        """
        super(LeNet5, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 6, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Calculate feature map size after convolution and pooling
        # For 32x32 input with the architecture above:
        # After first conv+pool: 32x32 -> 16x16
        # After second conv+pool: 16x16 -> 8x8
        # So features will be 16 channels of 8x8 = 16*8*8 = 1024
        self.feature_size = self._get_feature_size(IMG_SIZE, input_channels)
        
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_size, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, num_classes)
        )

    def _get_feature_size(self, input_size: Tuple[int, int], input_channels: int) -> int:
        """
        Calculate the size of the flattened feature vector after convolution layers.
        
        Args:
            input_size: Tuple of (height, width)
            input_channels: Number of input channels
            
        Returns:
            Size of flattened feature vector
        """
        # Create dummy input to calculate feature size
        dummy_input = torch.zeros(1, input_channels, *input_size)
        with torch.no_grad():
            features = self.features(dummy_input)
        return features.numel() // features.size(0)  # Divide by batch size (1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through network.
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor
        """
        x = self.features(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.classifier(x)
        return x


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience: int = 5, min_delta: float = 0, verbose: bool = True):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change in monitored value to be considered an improvement
            verbose: Whether to print messages
        """
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, val_loss: float, model: nn.Module, path: str) -> None:
        """
        Check whether to stop training.
        
        Args:
            val_loss: Validation loss
            model: Model to save
            path: Path to save model
        """
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0
            
    def save_checkpoint(self, val_loss: float, model: nn.Module, path: str) -> None:
        """
        Save model when validation loss improves.
        
        Args:
            val_loss: Validation loss
            model: Model to save
            path: Path to save model
        """
        if self.verbose:
            print(f"Validation loss decreased ({self.best_score:.6f} --> {-val_loss:.6f}). Saving model...")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(model.state_dict(), path)


def train_epoch(model: nn.Module, 
                train_loader: DataLoader, 
                criterion: nn.Module, 
                optimizer: optim.Optimizer, 
                device: torch.device) -> float:
    """
    Train model for one epoch.
    
    Args:
        model: Model to train
        train_loader: DataLoader for training data
        criterion: Loss function
        optimizer: Optimizer
        device: Device to use for training
        
    Returns:
        Average training loss
    """
    model.train()
    running_loss = 0.0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        # Zero the parameter gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(data)
        loss = criterion(outputs, target)
        
        # Backward pass and optimize
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item() * data.size(0)
        
        if batch_idx % 10 == 0:
            print(f"Train Batch: {batch_idx}/{len(train_loader)} "
                  f"Loss: {loss.item():.4f}")
    
    epoch_loss = running_loss / len(train_loader.dataset)
    return epoch_loss


def validate(model: nn.Module, 
             val_loader: DataLoader, 
             criterion: nn.Module,
             device: torch.device) -> Tuple[float, float]:
    """
    Validate model.
    
    Args:
        model: Model to validate
        val_loader: DataLoader for validation data
        criterion: Loss function
        device: Device to use for validation
        
    Returns:
        Tuple of (validation loss, accuracy)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            
            # Forward pass
            outputs = model(data)
            loss = criterion(outputs, target)
            
            # Statistics
            running_loss += loss.item() * data.size(0)
            
            # Calculate accuracy
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == target).sum().item()
    
    val_loss = running_loss / len(val_loader.dataset)
    accuracy = correct / len(val_loader.dataset)
    
    return val_loss, accuracy


def test(model: nn.Module, 
         test_loader: DataLoader, 
         criterion: nn.Module,
         device: torch.device) -> Tuple[float, float, Dict[int, Dict[str, float]]]:
    """
    Test model on test set.
    
    Args:
        model: Model to test
        test_loader: DataLoader for test data
        criterion: Loss function
        device: Device to use for testing
        
    Returns:
        Tuple of (test loss, accuracy, class metrics)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    
    # For per-class metrics
    class_correct = {i: 0 for i in range(NUM_CLASSES)}
    class_total = {i: 0 for i in range(NUM_CLASSES)}
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            
            # Forward pass
            outputs = model(data)
            loss = criterion(outputs, target)
            
            # Statistics
            running_loss += loss.item() * data.size(0)
            
            # Calculate accuracy
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == target).sum().item()
            
            # Calculate per-class accuracy
            for i in range(len(target)):
                label = target[i].item()
                class_total[label] += 1
                if predicted[i].item() == label:
                    class_correct[label] += 1
    
    test_loss = running_loss / len(test_loader.dataset)
    accuracy = correct / len(test_loader.dataset)
    
    # Calculate per-class metrics
    class_metrics = {}
    for i in range(NUM_CLASSES):
        if class_total[i] > 0:
            class_acc = class_correct[i] / class_total[i]
            class_metrics[i] = {
                'accuracy': class_acc,
                'samples': class_total[i]
            }
    
    return test_loss, accuracy, class_metrics


def plot_training_history(train_losses: List[float], 
                          val_losses: List[float], 
                          val_accuracies: List[float],
                          save_path: str = None) -> None:
    """
    Plot training history.
    
    Args:
        train_losses: List of training losses
        val_losses: List of validation losses
        val_accuracies: List of validation accuracies
        save_path: Path to save plot
    """
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 1, 1)
    plt.plot(train_losses, label='Train Loss', marker='o')
    plt.plot(val_losses, label='Validation Loss', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(2, 1, 2)
    plt.plot(val_accuracies, label='Validation Accuracy', marker='s', color='green')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
    
    plt.show()


def main():
    """Main function to train the model."""
    args = parse_args()
    
    # Set device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Data transforms
    # Training transform with data augmentation
    transform_train = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        v2.RandomRotation(30),
        v2.RandomHorizontalFlip(),
        v2.ColorJitter(brightness=0.15, contrast=0.15),
        v2.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.ToTensor()
    ])
    
    # Validation/test transform
    transform_val = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor()
    ])
    
    # Create datasets
    train_dataset = MetallographicDataset(
        root_dir=os.path.join(args.data_root, 'train'),
        transform=transform_train
    )
    
    val_dataset = MetallographicDataset(
        root_dir=os.path.join(args.data_root, 'val'),
        transform=transform_val
    )
    
    test_dataset = MetallographicDataset(
        root_dir=os.path.join(args.data_root, 'test'),
        transform=transform_val
    )
    
    # Check if datasets are empty
    if len(train_dataset) == 0:
        print("Error: Training dataset is empty! Please check data directory.")
        return
    
    if len(val_dataset) == 0:
        print("Error: Validation dataset is empty! Please check data directory.")
        return
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch, shuffle=True, num_workers=2
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch, shuffle=False, num_workers=2
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch, shuffle=False, num_workers=2
    )
    
    # Create model
    model = LeNet5(num_classes=NUM_CLASSES, input_channels=args.input_channels).to(device)
    print(model)
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(), lr=args.lr, momentum=args.momentum
    )
    
    # Early stopping
    early_stopping = EarlyStopping(
        patience=20, verbose=True
    )
    
    # Training loop
    train_losses = []
    val_losses = []
    val_accuracies = []
    
    print(f"Starting training for {args.epochs} epochs")
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        # Train
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        train_losses.append(train_loss)
        
        # Validate
        val_loss, val_accuracy = validate(
            model, val_loader, criterion, device
        )
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)
        
        print(f"Epoch {epoch+1} - "
              f"Train Loss: {train_loss:.4f}, "
              f"Val Loss: {val_loss:.4f}, "
              f"Val Accuracy: {val_accuracy:.4f}")
        
        # Early stopping check
        early_stopping(val_loss, model, os.path.join(args.save_dir, 'best_model.pth'))
        if early_stopping.early_stop:
            print("Early stopping triggered")
            break
    
    # Load best model
    model.load_state_dict(torch.load(os.path.join(args.save_dir, 'best_model.pth')))
    
    # Test
    test_loss, test_accuracy, class_metrics = test(
        model, test_loader, criterion, device
    )
    
    print(f"\nTest Results - "
          f"Loss: {test_loss:.4f}, "
          f"Accuracy: {test_accuracy:.4f}")
    
    print("\nPer-class accuracy:")
    for class_idx, metrics in sorted(class_metrics.items()):
        class_name = IDX_TO_CLASS.get(class_idx, f"Class {class_idx}")
        print(f"{class_name}: {metrics['accuracy']:.4f} ({metrics['samples']} samples)")
    
    # Plot and save training history
    plot_training_history(
        train_losses, val_losses, val_accuracies,
        os.path.join(args.save_dir, 'training_history.png')
    )
    
    # Save final model
    torch.save(model.state_dict(), os.path.join(args.save_dir, 'final_model.pth'))
    print(f"Saved final model to {os.path.join(args.save_dir, 'final_model.pth')}")


if __name__ == '__main__':
    main() 