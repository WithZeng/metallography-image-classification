# 改进版金相图像分类系统

本项目提供了一个改进版的金相图像分类系统，基于深度学习方法对8种金相结构进行识别和分类。

## 主要改进

与原始实现相比，改进版本包含以下优化：

1. **更强大的网络架构**
   - 添加了深度残差网络(ResNet)支持
   - 实现了改进版CNN架构，添加了批归一化和更多层
   - 支持灰度图和RGB图像输入

2. **高级训练技术**
   - 混合精度训练加速GPU训练
   - 梯度裁剪防止梯度爆炸
   - 学习率动态调整
   - 增强的早停机制

3. **更丰富的数据增强**
   - 随机裁剪、翻转
   - 颜色抖动
   - 高斯模糊
   - 亮度和对比度调整

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 使用GPU训练改进版模型

基础训练命令(默认使用改进版CNN)：

```bash
python improved_train.py --device cuda --batch 64
```

使用ResNet18模型训练：

```bash
python improved_train.py --device cuda --model resnet18 --batch 64
```

使用灰度图像训练(可能更适合金相图像)：

```bash
python improved_train.py --device cuda --model resnet18 --grayscale --batch 64
```

启用混合精度训练(更快速)：

```bash
python improved_train.py --device cuda --model resnet34 --mixed_precision --batch 128
```

完整的训练参数配置：

```bash
python improved_train.py --device cuda \
                        --model resnet18 \
                        --batch 64 \
                        --epochs 100 \
                        --lr 0.001 \
                        --weight_decay 1e-4 \
                        --patience 10 \
                        --mixed_precision \
                        --grayscale \
                        --num_workers 4
```

## 支持的模型

1. **ImprovedCNN** - 具有批归一化和Dropout的改进卷积网络
2. **ResNet18** - 18层残差网络，适合中等规模数据集
3. **ResNet34** - 34层残差网络，适合较大规模数据集

## 关键参数说明

- **--model**: 选择模型架构 (improved_cnn, resnet18, resnet34)
- **--batch**: 批量大小，可根据GPU显存调整
- **--lr**: 学习率，通常在0.0001~0.01之间
- **--epochs**: 训练轮数
- **--patience**: 早停耐心值，数值越大，模型训练越持久
- **--grayscale**: 使用灰度图训练，适合金相图像
- **--mixed_precision**: 启用混合精度训练，可加速GPU训练
- **--weight_decay**: 权重衰减系数，控制正则化强度
- **--num_workers**: 数据加载的工作线程数

## 模型评估

训练完成后，系统将自动：

1. 输出测试集上的整体准确率
2. 输出每个类别的准确率
3. 显示混淆矩阵，帮助分析误分类情况
4. 保存训练历史图表到指定目录

## 最佳实践

对于金相图像分类，我们建议：

1. 使用灰度图像(--grayscale)，因为金相结构的形态特征比颜色更重要
2. 尝试ResNet18或ResNet34模型获得更好的性能
3. 使用学习率为0.001的Adam优化器
4. 启用混合精度训练以加快训练速度
5. 设置较大的early stopping耐心值(10-15)让模型充分学习

## 结果分析

训练完成后，查看混淆矩阵可以分析不同类型金相结构之间的混淆情况，这有助于了解模型的弱点，并针对性改进。 