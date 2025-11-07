#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
批量评估ONNX模型在测试集上的性能，并生成各类别准确率图表
"""
import os
import random
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import onnxruntime
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import pandas as pd
from tqdm import tqdm

# 设置支持中文的字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 如果没有SimHei字体，请安装黑体字体或微软雅黑字体
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号

# 金相组织类别映射
CLASS_MAPPING = {
    'Ferrite': 0,     # 铁素体
    'Pearlite': 1,    # 珠光体
    'Cementite': 2,   # 渗碳体
    'Austenite': 3,   # 奥氏体
    'Martensite': 4,  # 马氏体
    'Bainite': 5,     # 贝氏体
    'Troostite': 6,   # 托氏体
    'Sorbite': 7      # 索氏体
}

# 反向映射，用于推理
IDX_TO_CLASS = {v: k for k, v in CLASS_MAPPING.items()}

# 中文类别映射（仅用于参考）
CHINESE_CLASS_MAPPING = {
    0: '铁素体',
    1: '珠光体',
    2: '渗碳体',
    3: '奥氏体',
    4: '马氏体',
    5: '贝氏体',
    6: '托氏体',
    7: '索氏体'
}

def parse_args():
    parser = argparse.ArgumentParser(description='批量评估ONNX模型在测试集上的性能')
    parser.add_argument('--test_dir', type=str, default='dataset/test', help='测试集目录')
    parser.add_argument('--model', type=str, default='models_resnet/model.onnx', help='ONNX模型路径')
    parser.add_argument('--grayscale', action='store_true', help='是否使用灰度图像作为输入')
    parser.add_argument('--img_size', type=int, default=32, help='输入图像大小')
    parser.add_argument('--batch_size', type=int, default=32, help='批处理大小')
    parser.add_argument('--samples_per_class', type=int, default=50, help='每个类别随机选择的样本数量')
    parser.add_argument('--use_chinese', action='store_true', help='使用中文显示类别名称（可能导致乱码）')
    parser.add_argument('--output_dir', type=str, default='evaluation_results', help='结果保存目录')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    return parser.parse_args()

def load_test_data(test_dir, img_size, grayscale, samples_per_class, seed=42):
    """加载测试数据，每个类别随机选择指定数量的样本"""
    random.seed(seed)
    
    # 定义图像预处理
    transform_list = [
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ]
    
    if grayscale:
        transform_list.insert(0, transforms.Grayscale())
    
    transform = transforms.Compose(transform_list)
    
    # 收集测试样本
    images = []
    labels = []
    
    # 中文文件夹名称到英文类别的映射
    folder_to_class = {
        '铁素体': 'Ferrite',
        '珠光体': 'Pearlite',
        '渗碳体': 'Cementite',
        '奥氏体': 'Austenite',
        '马氏体': 'Martensite',
        '贝氏体': 'Bainite',
        '托氏体': 'Troostite',
        '索氏体': 'Sorbite'
    }
    
    # 遍历每个类别文件夹
    for folder_name in os.listdir(test_dir):
        folder_path = os.path.join(test_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue
            
        # 获取对应的英文类别名称和索引
        if folder_name in folder_to_class:
            class_name = folder_to_class[folder_name]
            class_idx = CLASS_MAPPING[class_name]
        else:
            print(f"警告: 未知类别文件夹 {folder_name}")
            continue
        
        # 获取该类别下的所有图像
        img_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
        if not img_files:
            print(f"警告: 类别目录 {folder_path} 中未找到图像文件")
            continue
        
        # 随机选择指定数量的样本
        selected_files = random.sample(img_files, min(samples_per_class, len(img_files)))
        
        print(f"类别 {class_name}: 选择了 {len(selected_files)} 个样本")
        
        # 加载并预处理图像
        for img_file in selected_files:
            img_path = os.path.join(folder_path, img_file)
            try:
                img = Image.open(img_path).convert('RGB')
                img_tensor = transform(img)
                images.append(img_tensor)
                labels.append(class_idx)
            except Exception as e:
                print(f"加载图像 {img_path} 失败: {e}")
    
    if not images:
        raise ValueError("未能加载任何图像")
        
    return torch.stack(images), torch.tensor(labels)

def batch_inference(model_path, images, batch_size=32):
    """批量推理"""
    # 加载ONNX模型
    ort_session = onnxruntime.InferenceSession(model_path)
    
    # 存储预测结果
    all_predictions = []
    
    # 批量处理
    for i in tqdm(range(0, len(images), batch_size), desc="批量推理"):
        batch = images[i:i+batch_size].numpy()
        
        # 执行推理
        ort_inputs = {'input': batch}
        ort_output = ort_session.run(['output'], ort_inputs)[0]
        
        # 转换为PyTorch张量并应用softmax
        output_tensor = torch.tensor(ort_output)
        probabilities = F.softmax(output_tensor, dim=1)
        
        # 获取预测类别
        _, predictions = torch.max(probabilities, 1)
        all_predictions.extend(predictions.numpy())
    
    return np.array(all_predictions)

def plot_accuracy_by_class(true_labels, pred_labels, class_mapping, use_chinese=False, save_path=None):
    """绘制每个类别的准确率柱状图"""
    # 计算每个类别的准确率
    class_accuracies = {}
    
    for class_name, class_idx in class_mapping.items():
        # 获取该类别的样本索引
        class_indices = np.where(true_labels == class_idx)[0]
        
        if len(class_indices) == 0:
            continue
        
        # 计算该类别的准确率
        class_correct = np.sum(true_labels[class_indices] == pred_labels[class_indices])
        class_accuracy = class_correct / len(class_indices)
        
        class_accuracies[class_idx] = class_accuracy
    
    # 绘制柱状图
    plt.figure(figsize=(12, 8))
    
    # 准备数据
    indices = sorted(class_accuracies.keys())
    accuracies = [class_accuracies[idx] * 100 for idx in indices]
    
    if use_chinese:
        class_names = [CHINESE_CLASS_MAPPING[idx] for idx in indices]
    else:
        class_names = [IDX_TO_CLASS[idx] for idx in indices]
    
    # 绘制柱状图
    bars = plt.bar(class_names, accuracies)
    
    # 在柱子上添加准确率值
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 1,
                 f'{accuracies[i]:.1f}%',
                 ha='center', va='bottom', rotation=0)
    
    # 设置图表标题和标签
    plt.title('Accuracy by Class')
    plt.xlabel('Class')
    plt.ylabel('Accuracy (%)')
    plt.ylim(0, 105)  # 设置y轴范围，留出空间显示文本
    plt.xticks(rotation=45)  # 旋转x轴标签，避免重叠
    plt.tight_layout()
    
    # 保存图表
    if save_path:
        plt.savefig(save_path)
        print(f"类别准确率图表已保存至: {save_path}")
    
    plt.show()

def plot_confusion_matrix(true_labels, pred_labels, class_mapping, use_chinese=False, save_path=None):
    """绘制混淆矩阵"""
    # 计算混淆矩阵
    cm = confusion_matrix(true_labels, pred_labels)
    
    # 准备类别名称
    if use_chinese:
        class_names = [CHINESE_CLASS_MAPPING[i] for i in range(len(class_mapping))]
    else:
        class_names = [IDX_TO_CLASS[i] for i in range(len(class_mapping))]
    
    # 绘制混淆矩阵
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, 
                yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    
    # 保存图表
    if save_path:
        plt.savefig(save_path)
        print(f"混淆矩阵已保存至: {save_path}")
    
    plt.show()

def save_classification_report(true_labels, pred_labels, class_mapping, save_path):
    """保存分类报告"""
    # 准备类别名称
    class_names = list(class_mapping.keys())
    
    # 生成分类报告
    report = classification_report(true_labels, pred_labels, 
                                  target_names=class_names, 
                                  output_dict=True)
    
    # 转换为DataFrame并保存为CSV
    df = pd.DataFrame(report).transpose()
    df.to_csv(save_path)
    print(f"分类报告已保存至: {save_path}")

def main():
    # 解析命令行参数
    args = parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载测试数据
    print(f"从 {args.test_dir} 加载测试数据...")
    images, labels = load_test_data(args.test_dir, args.img_size, args.grayscale, 
                                   args.samples_per_class, args.seed)
    
    print(f"加载了 {len(images)} 个测试样本")
    
    # 批量推理
    print(f"使用模型 {args.model} 进行批量推理...")
    predictions = batch_inference(args.model, images, args.batch_size)
    
    # 计算总体准确率
    accuracy = accuracy_score(labels, predictions)
    print(f"总体准确率: {accuracy * 100:.2f}%")
    
    # 绘制每个类别的准确率柱状图
    print("生成各类别准确率图表...")
    plot_accuracy_by_class(labels.numpy(), predictions, CLASS_MAPPING, 
                          args.use_chinese, 
                          os.path.join(args.output_dir, 'class_accuracy.png'))
    
    # 绘制混淆矩阵
    print("生成混淆矩阵...")
    plot_confusion_matrix(labels.numpy(), predictions, CLASS_MAPPING, 
                         args.use_chinese, 
                         os.path.join(args.output_dir, 'confusion_matrix.png'))
    
    # 保存分类报告
    print("生成分类报告...")
    save_classification_report(labels.numpy(), predictions, CLASS_MAPPING, 
                              os.path.join(args.output_dir, 'classification_report.csv'))
    
    print(f"评估完成，结果已保存至 {args.output_dir}")

if __name__ == "__main__":
    main() 