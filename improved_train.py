import os
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
# 设置支持中文的字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 如果没有SimHei字体，请安装黑体字体或微软雅黑字体
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号
from typing import List, Tuple, Dict, Optional
from collections import defaultdict

# 导入自定义模型
from improved_model import resnet18, resnet34, small_resnet

# 常量定义
IMG_SIZE = (32, 32)  # 模型输入图像大小
NUM_CLASSES = 8  # 金相结构类别数
DATA_ROOT = './dataset'  # 默认数据根目录

# 类别映射（中文目录名到类别索引的映射）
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

# 反向映射（用于推理）
IDX_TO_CLASS = {v: k for k, v in CLASS_MAPPING.items()}


class MetallographicDataset(Dataset):
    """金相图像数据集"""
    
    def __init__(self, root_dir: str, transform=None, cache: bool = False):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.class_to_idx = CLASS_MAPPING
        self.cache = cache
        self.cached_samples = {}  # 用于缓存图像
        
        # 从目录结构加载所有样本
        for class_name in sorted(os.listdir(root_dir)):
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
                
            if class_name not in self.class_to_idx:
                print(f"警告: 未知类别 '{class_name}'，跳过")
                continue
                
            class_idx = self.class_to_idx[class_name]
            
            # 获取类别目录下的所有图像文件
            for img_file in os.listdir(class_dir):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    img_path = os.path.join(class_dir, img_file)
                    self.samples.append((img_path, class_idx))
        
        print(f"从{root_dir}中加载了{len(self.samples)}张图像，共{len(self.class_to_idx)}个类别")
        
        # 输出类别分布
        class_counts = defaultdict(int)
        for _, class_idx in self.samples:
            class_counts[class_idx] += 1
        
        if class_counts:
            print("类别分布:")
            for class_idx, count in sorted(class_counts.items()):
                class_name = [k for k, v in self.class_to_idx.items() if v == class_idx][0]
                print(f"{class_idx}: {class_name} - {count}张图像")

    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # 检查是否已缓存
        if self.cache and img_path in self.cached_samples:
            image = self.cached_samples[img_path]
        else:
            try:
                image = Image.open(img_path).convert('RGB')
                
                # 如果开启缓存，则保存图像
                if self.cache:
                    self.cached_samples[img_path] = image
                    
            except Exception as e:
                print(f"加载图像{img_path}时出错: {e}")
                # 创建占位图像（全黑）
                image = Image.new('RGB', IMG_SIZE, (0, 0, 0))
        
        if self.transform:
            image = self.transform(image)
            
        return image, label


class EarlyStopping:
    """早停机制，当验证集损失不再下降时停止训练"""
    
    def __init__(self, patience: int = 7, verbose: bool = True, delta: float = 0):
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = float('inf')
        
    def __call__(self, val_loss: float, model: nn.Module, path: str):
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0
            
    def save_checkpoint(self, val_loss: float, model: nn.Module, path: str):
        if self.verbose:
            print(f'验证损失减少 ({self.val_loss_min:.6f} --> {val_loss:.6f})。保存模型...')
        torch.save(model.state_dict(), path)
        self.val_loss_min = val_loss


def parse_args():
    """解析命令行参数"""
    
    parser = argparse.ArgumentParser(description='改进版金相图像分类训练脚本')
    
    # 数据相关参数
    parser.add_argument('--data_root', type=str, default=DATA_ROOT,
                       help=f'数据根目录 (default: {DATA_ROOT})')
    parser.add_argument('--batch', type=int, default=64,
                       help='批量大小 (default: 64)')
    parser.add_argument('--grayscale', action='store_true',
                       help='使用灰度图训练')
    parser.add_argument('--cache_images', action='store_true',
                       help='缓存图像以加速训练（需要更多内存）')
    
    # 模型相关参数
    parser.add_argument('--model', type=str, default='small_resnet', choices=['resnet18', 'resnet34', 'small_resnet'],
                       help='模型架构 (default: small_resnet)')
    
    # 训练相关参数                   
    parser.add_argument('--epochs', type=int, default=100,
                       help='训练轮数 (default: 100)')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='学习率 (default: 0.001)')
    parser.add_argument('--patience', type=int, default=10,
                       help='早停耐心值 (default: 10)')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='权重衰减 (default: 1e-4)')
    parser.add_argument('--mixed_precision', action='store_true',
                       help='使用混合精度训练')
                       
    # 设备和保存相关参数
    parser.add_argument('--device', type=str, default=None,
                       help='训练设备 (default: cuda if available, else cpu)')
    parser.add_argument('--save_dir', type=str, default='./models_resnet',
                       help='模型保存目录 (default: ./models_resnet)')
    parser.add_argument('--workers', type=int, default=4,
                       help='数据加载器的工作线程数 (default: 4)')
    
    return parser.parse_args()


def train_epoch(
    model: nn.Module, 
    train_loader: DataLoader, 
    criterion: nn.Module, 
    optimizer: optim.Optimizer, 
    device: torch.device,
    scaler: Optional[GradScaler] = None,
    mixed_precision: bool = False
):
    """训练单个epoch"""
    
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    batch_times = []
    
    start_time = time.time()
    
    for batch_idx, (data, target) in enumerate(train_loader):
        batch_start = time.time()
        data, target = data.to(device), target.to(device)
        
        # 清零参数梯度
        optimizer.zero_grad()
        
        # 混合精度训练
        if mixed_precision:
            with autocast():
                outputs = model(data)
                loss = criterion(outputs, target)
                
            # 使用GradScaler进行反向传播和优化
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            # 标准训练流程
            outputs = model(data)
            loss = criterion(outputs, target)
            loss.backward()
            optimizer.step()
        
        # 统计
        running_loss += loss.item() * data.size(0)
        _, predicted = outputs.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
        
        # 计算批次时间
        batch_end = time.time()
        batch_time = batch_end - batch_start
        batch_times.append(batch_time)
        
        if batch_idx % 20 == 0:  # 每20个batch输出一次
            avg_time = sum(batch_times[-20:]) / min(20, len(batch_times))
            print(f"训练批次: {batch_idx}/{len(train_loader)} "
                  f"损失: {loss.item():.4f} "
                  f"准确率: {100.*correct/total:.2f}% "
                  f"每批次时间: {avg_time:.4f}s")
    
    epoch_time = time.time() - start_time
    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = correct / total
    
    print(f"训练完成 - 损失: {epoch_loss:.4f}, 准确率: {epoch_acc:.4f}, "
          f"用时: {epoch_time:.2f}s, 每批次平均时间: {sum(batch_times)/len(batch_times):.4f}s")
    
    return epoch_loss, epoch_acc


def validate(
    model: nn.Module, 
    val_loader: DataLoader, 
    criterion: nn.Module, 
    device: torch.device,
    mixed_precision: bool = False
):
    """验证模型性能"""
    
    model.eval()
    val_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            
            if mixed_precision:
                with autocast():
                    output = model(data)
                    loss = criterion(output, target)
            else:
                output = model(data)
                loss = criterion(output, target)
            
            val_loss += loss.item() * data.size(0)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    val_loss /= len(val_loader.dataset)
    accuracy = correct / total
    
    return val_loss, accuracy


def evaluate_model(
    model: nn.Module, 
    test_loader: DataLoader, 
    criterion: nn.Module, 
    device: torch.device,
    mixed_precision: bool = False
):
    """详细评估模型性能，包括每个类别的准确率和混淆矩阵"""
    
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    class_correct = [0] * NUM_CLASSES
    class_total = [0] * NUM_CLASSES
    
    # 混淆矩阵
    confusion_matrix = torch.zeros(NUM_CLASSES, NUM_CLASSES)
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            
            if mixed_precision:
                with autocast():
                    output = model(data)
                    loss = criterion(output, target)
            else:
                output = model(data)
                loss = criterion(output, target)
            
            test_loss += loss.item() * data.size(0)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            # 更新每类统计和混淆矩阵
            for i in range(target.size(0)):
                label = target[i].item()
                pred = predicted[i].item()
                confusion_matrix[label, pred] += 1
                if label == pred:
                    class_correct[label] += 1
                class_total[label] += 1
    
    test_loss /= len(test_loader.dataset)
    test_accuracy = correct / total
    
    # 计算每类指标
    class_metrics = {}
    for i in range(NUM_CLASSES):
        if class_total[i] > 0:
            accuracy = class_correct[i] / class_total[i]
            # 计算精确率和召回率
            precision = confusion_matrix[i, i] / confusion_matrix[:, i].sum() if confusion_matrix[:, i].sum() > 0 else 0
            recall = confusion_matrix[i, i] / confusion_matrix[i, :].sum() if confusion_matrix[i, :].sum() > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            class_name = IDX_TO_CLASS.get(i, f"类别 {i}")
            class_metrics[class_name] = {
                "accuracy": float(accuracy),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "samples": class_total[i]
            }
    
    results = {
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "class_metrics": class_metrics,
        "confusion_matrix": confusion_matrix.cpu().numpy()
    }
    
    return results


def plot_training_history(
    train_losses: List[float], 
    val_losses: List[float], 
    train_accs: List[float], 
    val_accs: List[float], 
    save_path: str = None
):
    """绘制训练历史"""
    
    plt.figure(figsize=(12, 10))
    
    plt.subplot(2, 1, 1)
    plt.plot(train_losses, label='训练损失', marker='o')
    plt.plot(val_losses, label='验证损失', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('损失')
    plt.title('训练和验证损失')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(2, 1, 2)
    plt.plot(train_accs, label='训练准确率', marker='o', color='green')
    plt.plot(val_accs, label='验证准确率', marker='s', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('准确率')
    plt.title('训练和验证准确率')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
    
    plt.close()


def plot_confusion_matrix(cm, class_names, save_path=None):
    """绘制混淆矩阵"""
    
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('混淆矩阵')
    plt.colorbar()
    
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)
    
    # 添加文本注释
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            # 根据值是否为整数选择不同的格式
            if cm[i, j] == int(cm[i, j]):
                value_str = f"{int(cm[i, j])}"  # 整数显示为整数
            else:
                value_str = f"{cm[i, j]:.1f}"  # 浮点数显示一位小数
            
            plt.text(j, i, value_str,
                    horizontalalignment="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    plt.tight_layout()
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
    
    plt.close()


def create_model(model_name, input_channels):
    """创建模型实例"""
    
    if model_name == 'resnet18':
        return resnet18(num_classes=NUM_CLASSES, input_channels=input_channels)
    elif model_name == 'resnet34':
        return resnet34(num_classes=NUM_CLASSES, input_channels=input_channels)
    elif model_name == 'small_resnet':
        return small_resnet(num_classes=NUM_CLASSES, input_channels=input_channels)
    else:
        raise ValueError(f"未知模型: {model_name}")


def get_transforms(args):
    """获取数据变换"""
    
    # 训练数据变换（带数据增强）
    train_transforms = []
    
    # 添加基本变换
    train_transforms.extend([
        transforms.Resize(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.1)
    ])
    
    # 随机应用增强变换
    train_transforms.append(
        transforms.RandomApply([
            transforms.GaussianBlur(3, sigma=(0.1, 2.0)),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        ], p=0.5)
    )
    
    # 如果使用灰度图
    if args.grayscale:
        train_transforms.append(transforms.Grayscale())
    
    # 最后添加转换为张量
    train_transforms.append(transforms.ToTensor())
    
    # 验证/测试数据变换
    val_transforms = []
    val_transforms.append(transforms.Resize(IMG_SIZE))
    if args.grayscale:
        val_transforms.append(transforms.Grayscale())
    val_transforms.append(transforms.ToTensor())
    
    return transforms.Compose(train_transforms), transforms.Compose(val_transforms)


def main():
    """主函数"""
    
    # 解析命令行参数
    args = parse_args()
    
    # 设置设备
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 输入通道数
    input_channels = 1 if args.grayscale else 3
    
    # 获取数据变换
    transform_train, transform_val = get_transforms(args)
    
    # 创建数据集
    train_dataset = MetallographicDataset(
        root_dir=os.path.join(args.data_root, 'train'),
        transform=transform_train,
        cache=args.cache_images
    )
    
    val_dataset = MetallographicDataset(
        root_dir=os.path.join(args.data_root, 'val'),
        transform=transform_val,
        cache=args.cache_images
    )
    
    test_dataset = MetallographicDataset(
        root_dir=os.path.join(args.data_root, 'test'),
        transform=transform_val,
        cache=args.cache_images
    )
    
    # 检查数据集是否为空
    if len(train_dataset) == 0:
        print("错误: 训练数据集为空！请检查数据目录。")
        return
    
    if len(val_dataset) == 0:
        print("错误: 验证数据集为空！请检查数据目录。")
        return
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch, 
        shuffle=True, 
        num_workers=args.workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch, 
        shuffle=False, 
        num_workers=args.workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.batch, 
        shuffle=False, 
        num_workers=args.workers,
        pin_memory=True
    )
    
    # 创建模型
    print(f"创建{args.model}模型，输入通道: {input_channels}")
    model = create_model(args.model, input_channels).to(device)
    
    # 定义损失函数、优化器和学习率调度器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.5, 
        patience=5
    )
    # 注：verbose参数在当前PyTorch版本不支持，已移除
    
    # 早停
    early_stopping = EarlyStopping(patience=args.patience, verbose=True)
    
    # 混合精度训练
    scaler = GradScaler() if args.mixed_precision else None
    
    # 训练循环
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    print(f"开始训练{args.epochs}个epoch")
    total_start_time = time.time()
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        epoch_start_time = time.time()
        
        # 训练
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler=scaler, mixed_precision=args.mixed_precision
        )
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # 验证
        val_loss, val_accuracy = validate(
            model, val_loader, criterion, device,
            mixed_precision=args.mixed_precision
        )
        val_losses.append(val_loss)
        val_accs.append(val_accuracy)
        
        # 学习率调整
        scheduler.step(val_loss)
        
        epoch_time = time.time() - epoch_start_time
        
        print(f"Epoch {epoch+1} - "
              f"训练损失: {train_loss:.4f}, "
              f"训练准确率: {train_acc:.4f}, "
              f"验证损失: {val_loss:.4f}, "
              f"验证准确率: {val_accuracy:.4f}, "
              f"用时: {epoch_time:.2f}s")
        
        # 早停检查
        early_stopping(val_loss, model, os.path.join(args.save_dir, 'best_model.pth'))
        if early_stopping.early_stop:
            print("早停触发")
            break
        
        # 每个epoch保存训练曲线
        if (epoch + 1) % 5 == 0 or epoch == 0:
            plot_training_history(
                train_losses, val_losses, train_accs, val_accs,
                os.path.join(args.save_dir, 'training_history.png')
            )
    
    total_training_time = time.time() - total_start_time
    hours, remainder = divmod(total_training_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"\n总训练时间: {int(hours)}小时 {int(minutes)}分钟 {int(seconds)}秒")
    
    # 加载最佳模型
    model.load_state_dict(torch.load(os.path.join(args.save_dir, 'best_model.pth')))
    
    # 测试评估
    test_results = evaluate_model(
        model, test_loader, criterion, device,
        mixed_precision=args.mixed_precision
    )
    
    print(f"\n测试结果 - 损失: {test_results['test_loss']:.4f}, 准确率: {test_results['test_accuracy']:.4f}")
    
    print("\n每类指标:")
    for class_name, metrics in test_results['class_metrics'].items():
        print(f"{class_name}: "
              f"准确率: {metrics['accuracy']:.4f}, "
              f"精确率: {metrics['precision']:.4f}, "
              f"召回率: {metrics['recall']:.4f}, "
              f"F1: {metrics['f1']:.4f}, "
              f"样本数: {metrics['samples']}")
    
    # 绘制混淆矩阵
    class_names = [IDX_TO_CLASS.get(i, f"类别 {i}") for i in range(NUM_CLASSES)]
    plot_confusion_matrix(
        test_results['confusion_matrix'],
        class_names,
        os.path.join(args.save_dir, 'confusion_matrix.png')
    )
    
    # 绘制并保存训练历史
    plot_training_history(
        train_losses, val_losses, train_accs, val_accs,
        os.path.join(args.save_dir, 'training_history.png')
    )
    
    # 保存最终模型
    torch.save(model.state_dict(), os.path.join(args.save_dir, 'final_model.pth'))
    print(f"最终模型保存到 {os.path.join(args.save_dir, 'final_model.pth')}")


if __name__ == "__main__":
    main() 