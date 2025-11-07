#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluate the trained model on the test set and visualize results
"""
import os
import argparse
import torch
import numpy as np
from PIL import Image
import torch.nn.functional as F
from torchvision import transforms
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
# 设置支持中文的字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 如果没有SimHei字体，请安装黑体字体或微软雅黑字体
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号
import seaborn as sns
from typing import List, Tuple, Dict, Optional, Any, Union
import pandas as pd
from tqdm import tqdm
# 修改导入，使用improved_model中的模型定义
from improved_model import resnet18, resnet34
# 导入LeNet5模型
from LeNet5V3 import MyLeNet5

# Class mapping (should be consistent with training script)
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

# 添加中英文类别映射
CLASS_MAPPING_EN = {
    '铁素体': 'Ferrite',
    '珠光体': 'Pearlite',
    '渗碳体': 'Cementite',
    '奥氏体': 'Austenite',
    '马氏体': 'Martensite',
    '贝氏体': 'Bainite',
    '托氏体': 'Troostite',
    '索氏体': 'Sorbite'
}

# 或者直接使用英文映射
IDX_TO_CLASS_EN = {
    0: 'Ferrite',
    1: 'Pearlite',
    2: 'Cementite',
    3: 'Austenite',
    4: 'Martensite',
    5: 'Bainite',
    6: 'Troostite',
    7: 'Sorbite'
}


# Define dataset class
class MetallographicDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir, transform=None, filter_pattern='*'):
        self.root_dir = root_dir
        self.transform = transform
        self.filter_pattern = filter_pattern
        self.samples = []
        
        import glob
        # For each class directory
        for class_name in os.listdir(root_dir):
            class_dir = os.path.join(root_dir, class_name)
            if os.path.isdir(class_dir):
                # Get all images matching the filter pattern
                class_idx = CLASS_MAPPING.get(class_name)
                if class_idx is not None:
                    for img_path in glob.glob(os.path.join(class_dir, filter_pattern)):
                        self.samples.append((img_path, class_idx))
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, class_idx = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, class_idx


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for evaluation."""
    parser = argparse.ArgumentParser(description='Metallographic structure classification evaluation')
    parser.add_argument('--test_dir', type=str, default='dataset/test', help='Directory containing test images')
    parser.add_argument('--model', type=str, default='models_resnet/best_model.pth', help='Path to the trained model file')
    parser.add_argument('--img_size', type=int, default=32, help='Image size for model input')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size for evaluation')
    parser.add_argument('--grayscale', action='store_true', help='Use grayscale input (1 channel)')
    parser.add_argument('--use_cuda', action='store_true', help='Use CUDA if available')
    parser.add_argument('--save_results', action='store_true', help='Save evaluation results')
    parser.add_argument('--output_dir', type=str, default='evaluation_results', help='Directory to save results')
    parser.add_argument('--filters', type=str, default='*_gray.png', help='File pattern to filter images (default: *_gray.png)')
    parser.add_argument('--model_type', type=str, default='resnet34', choices=['resnet18', 'resnet34', 'lenet5'], 
                      help='Model architecture to use (default: resnet34)')
    parser.add_argument('--strict_loading', action='store_true', 
                      help='Use strict mode when loading model weights (default: False)')
    return parser.parse_args()


def load_checkpoint(checkpoint_path: str, device: torch.device) -> Dict[str, Any]:
    """
    加载检查点文件，自动处理不同格式
    
    Args:
        checkpoint_path: 检查点文件路径
        device: 设备
        
    Returns:
        包含模型状态字典的字典
    """
    print(f"正在加载模型权重文件: {checkpoint_path}")
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # 分析加载的内容
        if isinstance(checkpoint, dict):
            if 'state_dict' in checkpoint:
                print("检测到完整检查点格式（包含state_dict）")
                state_dict = checkpoint['state_dict']
            elif 'model_state_dict' in checkpoint:
                print("检测到完整检查点格式（包含model_state_dict）") 
                state_dict = checkpoint['model_state_dict']
            elif len(checkpoint) > 0 and all(isinstance(k, str) for k in checkpoint.keys()):
                # 可能是直接保存的state_dict
                print("检测到直接保存的state_dict格式")
                state_dict = checkpoint
            else:
                print("未知的检查点格式，尝试直接使用")
                state_dict = checkpoint
        elif isinstance(checkpoint, torch.nn.Module):
            print("检测到直接保存的模型对象")
            state_dict = checkpoint.state_dict()
        else:
            print(f"未知的检查点类型: {type(checkpoint)}")
            state_dict = checkpoint  # 尝试直接使用
        
        return state_dict
    except Exception as e:
        print(f"加载检查点文件失败: {e}")
        raise


def load_test_data(test_dir: str, img_size: int, batch_size: int, grayscale: bool, filters: str) -> torch.utils.data.DataLoader:
    """
    Load test data from the test directory.
    
    Args:
        test_dir: Directory containing test images organized in class folders
        img_size: Target size for the images
        batch_size: Batch size for evaluation
        grayscale: Whether to use grayscale images
        filters: File pattern to filter images
        
    Returns:
        DataLoader for test data
    """
    # Define transform
    transform_list = [
        transforms.Resize((img_size, img_size)),
    ]
    
    if grayscale:
        transform_list.append(transforms.Grayscale())
        
    transform_list.append(transforms.ToTensor())
    
    transform = transforms.Compose(transform_list)
    
    # Create dataset and dataloader
    test_dataset = MetallographicDataset(test_dir, transform=transform, filter_pattern=filters)
    # Set num_workers=0 to avoid multiprocessing issues
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return test_loader


def evaluate_model(model: torch.nn.Module, test_loader: torch.utils.data.DataLoader, device: torch.device) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Evaluate the model on the test set.
    
    Args:
        model: Trained model
        test_loader: DataLoader for test data
        device: Device to run evaluation on
        
    Returns:
        Tuple of (accuracy, true labels, predicted labels)
    """
    model.eval()
    true_labels = []
    pred_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            
            true_labels.extend(labels.cpu().numpy())
            pred_labels.extend(preds.cpu().numpy())
    
    # Calculate accuracy
    accuracy = accuracy_score(true_labels, pred_labels)
    
    return accuracy, np.array(true_labels), np.array(pred_labels)


def plot_confusion_matrix(true_labels: np.ndarray, pred_labels: np.ndarray, save_path: Optional[str] = None) -> None:
    """
    Plot confusion matrix.
    
    Args:
        true_labels: Ground truth labels
        pred_labels: Predicted labels
        save_path: Path to save the plot, if None, the plot will only be displayed
    """
    # Calculate confusion matrix
    cm = confusion_matrix(true_labels, pred_labels)
    
    # Class names for the plot
    class_names = [IDX_TO_CLASS_EN[i] for i in range(len(CLASS_MAPPING_EN))]
    
    # Create figure
    plt.figure(figsize=(10, 8))
    
    # Plot confusion matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    
    # Set tight layout
    plt.tight_layout()
    
    # Save or display
    if save_path:
        plt.savefig(save_path)
        print(f"Confusion matrix saved to {save_path}")
    
    plt.show()


def save_classification_report(true_labels: np.ndarray, pred_labels: np.ndarray, save_path: str) -> None:
    """
    Save classification report.
    
    Args:
        true_labels: Ground truth labels
        pred_labels: Predicted labels
        save_path: Path to save the report
    """
    # Calculate classification report
    class_names = [IDX_TO_CLASS_EN[i] for i in range(len(CLASS_MAPPING_EN))]
    report = classification_report(true_labels, pred_labels, target_names=class_names, output_dict=True)
    
    # Convert to DataFrame and save as CSV
    df = pd.DataFrame(report).transpose()
    df.to_csv(save_path)
    print(f"Classification report saved to {save_path}")


def main() -> None:
    """Main function for evaluation."""
    # Parse arguments
    args = parse_args()
    
    # Check if test directory exists
    if not os.path.exists(args.test_dir):
        print(f"Error: Test directory {args.test_dir} not found")
        return
        
    # Check if model file exists
    if not os.path.exists(args.model):
        print(f"Error: Model file {args.model} not found")
        return
        
    # Set device
    device = torch.device('cuda' if args.use_cuda and torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory if saving results
    if args.save_results:
        os.makedirs(args.output_dir, exist_ok=True)
    
    # Load test data
    print(f"Loading test data from {args.test_dir}")
    test_loader = load_test_data(args.test_dir, args.img_size, args.batch_size, args.grayscale, args.filters)
    print(f"Found {len(test_loader.dataset)} test images")
    
    # Load model
    input_channels = 1 if args.grayscale else 3
    try:
        # 根据选择的模型类型创建模型
        print(f"Creating model architecture: {args.model_type}")
        if args.model_type == 'resnet18':
            model = resnet18(num_classes=len(CLASS_MAPPING), input_channels=input_channels)
        elif args.model_type == 'lenet5':
            model = MyLeNet5()
        else:  # 默认使用 resnet34
            model = resnet34(num_classes=len(CLASS_MAPPING), input_channels=input_channels)
        
        model.to(device)
        
        # 加载权重
        state_dict = load_checkpoint(args.model, device)
        
        # 尝试加载模型权重
        try:
            model.load_state_dict(state_dict, strict=args.strict_loading)
            print(f"Model loaded successfully from {args.model} with strict={args.strict_loading}")
        except RuntimeError as e:
            print(f"Error loading model with strict mode: {e}")
            if args.strict_loading:
                print("Trying with strict=False...")
                model.load_state_dict(state_dict, strict=False)
                print("Model loaded with strict=False (some weights may not be properly loaded)")
    except Exception as e:
        print(f"Failed to load model: {e}")
        print("\nTrying alternative model architecture...")
        
        # 尝试另一种模型架构
        try:
            # 如果是lenet5，尝试使用resnet34；否则，在resnet18和resnet34之间切换
            if args.model_type == 'lenet5':
                alternate_model_type = 'resnet34'
            else:
                alternate_model_type = 'resnet18' if args.model_type == 'resnet34' else 'resnet34'
            
            print(f"Trying {alternate_model_type} architecture...")
            
            if alternate_model_type == 'resnet18':
                model = resnet18(num_classes=len(CLASS_MAPPING), input_channels=input_channels)
            else:
                model = resnet34(num_classes=len(CLASS_MAPPING), input_channels=input_channels)
                
            model.to(device)
            state_dict = load_checkpoint(args.model, device)
            model.load_state_dict(state_dict, strict=False)
            print(f"Model loaded successfully with alternate architecture {alternate_model_type}")
        except Exception as e2:
            print(f"Alternative approach also failed: {e2}")
            print("\nSuggested solutions:")
            print("1. Check if the model file matches the expected architecture")
            print("2. Use the same model architecture that was used during training")
            print("3. Try running with --strict_loading=False")
            return
    
    # Evaluate model
    print("Evaluating model...")
    accuracy, true_labels, pred_labels = evaluate_model(model, test_loader, device)
    print(f"Test accuracy: {accuracy*100:.2f}%")
    
    # Display and save confusion matrix
    print("Generating confusion matrix...")
    if args.save_results:
        cm_path = os.path.join(args.output_dir, 'confusion_matrix.png')
        plot_confusion_matrix(true_labels, pred_labels, cm_path)
        
        # Save classification report
        report_path = os.path.join(args.output_dir, 'classification_report.csv')
        save_classification_report(true_labels, pred_labels, report_path)
        
        # Save predictions for further analysis
        predictions = [{'true': int(t), 'pred': int(p), 'true_class': IDX_TO_CLASS_EN[t], 'pred_class': IDX_TO_CLASS_EN[p]} 
                      for t, p in zip(true_labels, pred_labels)]
        pd.DataFrame(predictions).to_csv(os.path.join(args.output_dir, 'predictions.csv'), index=False)
    else:
        plot_confusion_matrix(true_labels, pred_labels)


if __name__ == "__main__":
    main() 