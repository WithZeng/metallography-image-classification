# 金相组织结构分类系统

本项目实现了一个基于深度学习的金相组织结构图像分类器，使用了LeNet5和改进的ResNet架构。代码库包含了数据预处理、数据增强、模型训练和推理的完整流程。

## 数据集

数据集包含8种金相组织结构的图像：

1. 铁素体
2. 珠光体
3. 渗碳体
4. 奥氏体
5. 马氏体
6. 贝氏体
7. 托氏体
8. 索氏体

原始数据集统计：
- 总图像数：2,382张
- 训练集：1,660张
- 验证集：360张
- 测试集：362张

## 数据增强

实现了两种互补的数据增强方法：

### 1. 通用图像增强（`augment_dataset.py`）

该脚本应用各种变换以增加数据集多样性：

- 亮度调整
- 对比度增强
- 锐度调整
- 噪声添加（高斯和椒盐噪声）
- 图像滤波（模糊、中值、高斯、双边）
- 直方图均衡化
- CLAHE（对比度受限的自适应直方图均衡化）
- 伽马校正
- 随机旋转

### 2. 灰度增强（`enhance_grayscale.py`）

该脚本应用专门针对金相图像的灰度技术：

- 灰度转换
- 对比度调整
- 直方图均衡化
- 自适应直方图均衡化
- 伽马校正
- 阈值处理（二值化、Otsu、自适应）
- 中值滤波
- 双边滤波
- 非锐化掩蔽

### 增强结果

应用两种增强方法（每种5倍增强加保留原始图像）后，数据集规模显著增加：

| 数据集划分 | 原始数量 | 增强后数量 |
|---------|---------|-----------|
| 训练集   | 1,660   | 38,306    |
| 验证集   | 360     | 2,880     |
| 测试集   | 362     | 2,896     |
| 总计    | 2,382   | 44,082    |

这代表了约18.5倍的数据集规模增长。

## 使用方法

### 数据准备

原始数据集应按以下结构组织：
```
dataset/
  train/
    类别1/
      图像1.png
      图像2.png
      ...
    类别2/
      ...
  val/
    ...
  test/
    ...
```

### 运行数据增强

运行完整的增强流程：

```bash
# 运行标准增强
python run_augmentation.py --augmentation_factor 5 --preserve_originals

# 运行灰度增强
python run_grayscale.py --enhancement_factor 5 --preserve_originals
```

### 可视化样本

查看原始和增强图像的样本：

```bash
python show_samples.py --class_name 铁素体 --sample_count 3
```

### 模型训练

#### 基础训练命令

```bash
# 训练LeNet5模型
python train.py --data_root dataset_augmented --batch 32 --epochs 50

# 训练改进的ResNet18模型
python improved_train.py --model resnet18 --grayscale --batch 64 --device cuda --epochs 50 --patience 10

# 训练small_resnet模型（轻量级）
python improved_train.py --model small_resnet --grayscale --batch 96 --device cuda --epochs 50
```

#### 高性能训练（RTX 4060 8GB 或类似GPU）

```bash
# ResNet34高效训练配置
python improved_train.py --model resnet34 --grayscale --batch 96 --device cuda --epochs 100 --lr 0.001 --patience 20 --mixed_precision --workers 6 --save_dir models_resnet34
```

优化参数说明：
- `--batch 96`: 适合8GB显存GPU的批量大小
- `--mixed_precision`: 启用FP16混合精度训练，提速1.5-2倍
- `--patience 20`: 增大早停耐心值，避免过早停止训练
- `--workers 6`: 增加数据加载线程数
- `--save_dir models_resnet34`: 指定保存目录

### 模型评估

```bash
# 评估LeNet5模型
python evaluate_model.py --model models/best_model.pth --model_type lenet5 --grayscale --save_results --output_dir lenet5_evaluation_results

# 评估ResNet34模型
python evaluate_model.py --model models_resnet34/best_model.pth --model_type resnet34 --grayscale --save_results --output_dir resnet34_evaluation_results

# 使用特定测试集和过滤器
python evaluate_model.py --test_dir dataset/test --filters "*_gray.png" --grayscale --use_cuda --save_results --model models_resnet34/best_model.pth --model_type resnet34
```

### 模型推理

```bash
# 使用LeNet5模型推理
python infer.py --img 图像路径.png --model models/best_model.pth

# 使用ResNet模型推理（推荐）
python infer.py --img 图像路径.png --model models_resnet18/best_model.pth --grayscale --use_cuda

# 随机测试图像
python infer.py --random_test --model models_resnet34/best_model.pth --grayscale --use_cuda
```

### ONNX转换与推理

```bash
# 将PyTorch模型转换为ONNX格式
python pth2onnx.py --model_path models_resnet34/best_model.pth --onnx_path models_resnet34/model.onnx --model_type resnet34 --grayscale --weights_only --use_cpu --opset_version 10

# 使用ONNX模型进行推理
python onnx_predict_img.py --model models_resnet34/model.onnx --grayscale --img dataset/test/铁素体/1.0982_S460MC_04_0_0_aug_1.png
```

## 项目结构

```
project_root/
├── raw/                       # 原始金相组织图像（按类别分文件夹）
├── dataset/                   # 预处理后的数据集
│   ├── train/                 # 训练集
│   ├── val/                   # 验证集
│   └── test/                  # 测试集
├── models/                    # 保存LeNet5模型目录
│   ├── best_model.pth         # 训练中验证集最佳模型
│   └── final_model.pth        # 最终模型
├── models_resnet/             # 保存ResNet18模型目录
│   └── best_model.pth         # ResNet18最佳模型
├── models_resnet34/           # 保存ResNet34模型目录
│   └── best_model.pth         # ResNet34最佳模型
├── evaluation_results/        # 模型评估结果目录
│   ├── confusion_matrix.png   # 混淆矩阵可视化
│   ├── classification_report.csv # 分类报告
│   └── predictions.csv        # 预测结果
├── lenet5_evaluation_results/ # LeNet5评估结果目录
├── resnet34_evaluation_results/ # ResNet34评估结果目录
├── preprocess.py              # 数据预处理脚本
├── train.py                   # LeNet5模型训练脚本
├── improved_train.py          # 改进的ResNet模型训练脚本（完整版）
├── simple_improved_train.py   # 改进的ResNet模型训练脚本（简化版）
├── infer.py                   # 模型推理脚本
├── evaluate_model.py          # 模型评估脚本
├── batch_evaluate_model.py    # 批量评估脚本
├── pth2onnx.py                # PyTorch模型转ONNX脚本
├── onnx_predict_img.py        # ONNX模型推理脚本
├── LeNet5V3.py                # 原始LeNet5实现
├── improved_model.py          # 改进的ResNet模型实现
├── eaidk_deployment.md        # EAIDK-610部署指南
└── README.md                  # 项目说明文档
```

## 使用流程

### 1. 数据预处理

从原始金相图像生成训练集、验证集和测试集：

```bash
# 基本使用（使用默认参数）
python preprocess.py --input raw --output dataset --patch 128 --stride 64

# 完整参数示例
python preprocess.py --input raw --output dataset --patch 128 --stride 64 --val_ratio 0.15 --test_ratio 0.15 --min_std 2 --debug --no_filter
```

可选参数：
- `--input`: 原始图像根目录 (默认: raw)
- `--output`: 输出目录 (默认: dataset)
- `--patch`: 切片尺寸 (默认: 128)
- `--stride`: 滑动窗口步长 (默认: patch/2)
- `--val_ratio`: 验证集比例 (默认: 0.15)
- `--test_ratio`: 测试集比例 (默认: 0.15)
- `--min_std`: 方差过滤阈值 (默认: 2)
- `--max_mean`: 亮度过滤阈值 (默认: 245)
- `--debug`: 显示调试信息
- `--clean`: 清除输出目录后再处理
- `--no_filter`: 禁用基于方差和亮度的过滤

### 2. 模型训练

#### 2.1 LeNet5模型训练（原始模型）

使用预处理后的数据集训练LeNet5模型：

```bash
# 基本使用
python train.py --epochs 30 --batch 8

# 完整参数示例
python train.py --epochs 30 --batch 8 --lr 0.01 --momentum 0.9 --input_channels 3 --data_root dataset --save_dir models
```

可选参数：
- `--epochs`: 训练轮数 (默认: 30)
- `--batch`: 批量大小 (默认: 8)
- `--lr`: 学习率 (默认: 0.01)
- `--momentum`: SGD动量 (默认: 0.9)
- `--data_root`: 数据集根目录 (默认: dataset)
- `--save_dir`: 模型保存目录 (默认: models)
- `--device`: 使用设备，可选cpu或cuda (默认: 自动检测)
- `--input_channels`: 输入通道数 (默认: 3，对应RGB图像)

训练过程会生成：
- `models/best_model.pth`: 验证集上性能最好的模型
- `models/final_model.pth`: 训练完成后的最终模型
- `models/training_history.png`: 训练和验证曲线图

#### 2.2 ResNet模型训练（改进模型）

使用预处理后的数据集训练改进的ResNet模型：

```bash
# 简化版训练脚本
python simple_improved_train.py --model_type resnet18 --grayscale --batch 64 --device cuda --patience 10 --epochs 50 --workers 4

# 完整版训练脚本（更多功能）
python improved_train.py --model resnet34 --grayscale --batch 96 --device cuda --patience 20 --epochs 100 --mixed_precision --workers 6 --save_dir models_resnet34
```

可选参数：
- `--data_root`: 数据根目录 (默认: dataset)
- `--batch`: 批量大小 (默认: 32)
- `--grayscale`: 使用灰度图训练 (默认: False)
- `--epochs`: 训练轮数 (默认: 50)
- `--lr`: 学习率 (默认: 0.001)
- `--patience`: 早停耐心值 (默认: 7)
- `--device`: 训练设备，可选cpu或cuda (默认: 自动检测)
- `--save_dir`: 模型保存目录 (默认: models_resnet)
- `--mixed_precision`: 启用混合精度训练 (默认: False)
- `--workers`: 数据加载工作线程数 (默认: 4)
- `--weight_decay`: 权重衰减系数 (默认: 1e-4)

训练过程会生成：
- `models_resnet/best_model.pth`: 验证集上性能最好的模型
- `models_resnet/training_history.png`: 训练和验证曲线图

### 3. 模型评估

评估模型性能并生成报告：

```bash
# 评估LeNet5模型
python evaluate_model.py --model models/best_model.pth --model_type lenet5 --grayscale --save_results --output_dir lenet5_evaluation_results

# 评估ResNet34模型
python evaluate_model.py --model models_resnet34/best_model.pth --model_type resnet34 --grayscale --save_results --output_dir resnet34_evaluation_results
```

可选参数：
- `--test_dir`: 测试数据目录 (默认: dataset/test)
- `--model`: 模型文件路径 (默认: models_resnet/best_model.pth)
- `--model_type`: 模型类型，可选resnet18、resnet34、lenet5 (默认: resnet34)
- `--grayscale`: 使用灰度图像 (默认: False)
- `--img_size`: 图像大小 (默认: 32)
- `--batch_size`: 评估批量大小 (默认: 64)
- `--use_cuda`: 使用CUDA加速 (默认: False)
- `--save_results`: 保存评估结果 (默认: False)
- `--output_dir`: 结果保存目录 (默认: evaluation_results)
- `--filters`: 文件过滤模式 (默认: *.png)

### 4. 模型转换与部署

将PyTorch模型转换为ONNX格式并部署到EAIDK-610：

```bash
# 转换模型
python pth2onnx.py --model_path models_resnet34/best_model.pth --onnx_path models_resnet34/model.onnx --model_type resnet34 --grayscale --weights_only --use_cpu --opset_version 10

# EAIDK-610上运行推理
python onnx_predict_img.py --model models_resnet34/model.onnx --grayscale --img test_image.png --use_ascii
```

更多关于EAIDK-610部署的详细信息，请参考`eaidk_deployment.md`文档。

### 5. 模型比较

比较不同模型架构的性能：

```bash
# 生成模型比较图表
python compare_models.py --lenet5_dir lenet5_evaluation_results --resnet18_dir evaluation_results --resnet34_dir resnet34_evaluation_results --output comparison_results
```

## 模型性能对比

| 模型架构 | 总体准确率 | 训练时间 | 推理速度 | 模型大小 |
|---------|-----------|---------|---------|---------|
| LeNet5   | <待填充>  | 较快     | 较快     | 较小    |
| ResNet18 | 87.8%    | 中等     | 中等     | 中等    |
| ResNet34 | <待填充>  | 较慢     | 较慢     | 较大    |

## 贡献与问题反馈

如有问题或建议，请提交issue或联系项目维护者。 