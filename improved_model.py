import torch
import torch.nn as nn
import torch.nn.functional as F

# 常量定义
NUM_CLASSES = 8  # 金相结构类别数


# ResNet的基本模块 - 残差块
class ResidualBlock(nn.Module):
    """残差块实现，包含两个带批归一化和ReLU激活的卷积层以及跳跃连接"""
    
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.dropout = nn.Dropout(0.2)  # 添加dropout进行正则化
        
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.dropout(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
            
        out += identity
        out = F.relu(out)
        
        return out


# ResNet模型定义
class ResNet(nn.Module):
    """ResNet模型，适用于金相图像分类"""
    
    def __init__(self, block, layers, num_classes=NUM_CLASSES, input_channels=3):
        super(ResNet, self).__init__()
        self.in_channels = 64
        
        # 初始层
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=3, 
                               stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        
        # 残差层
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        
        # 全局平均池化和全连接层
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.5)  # 最后分类层前添加dropout
        self.fc = nn.Linear(512, num_classes)
        
        # 权重初始化
        self._initialize_weights()
        
    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
            
        layers = []
        # 添加第一个块，可能需要下采样
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        
        # 更新输入通道数为当前输出通道数
        self.in_channels = out_channels
        
        # 添加剩余块
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))
            
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        """使用Kaiming初始化卷积层权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        
        return x


# 提供不同深度的ResNet模型
def resnet18(num_classes=NUM_CLASSES, input_channels=3):
    """ResNet-18模型"""
    return ResNet(ResidualBlock, [2, 2, 2, 2], num_classes, input_channels)


def resnet34(num_classes=NUM_CLASSES, input_channels=3):
    """ResNet-34模型"""
    return ResNet(ResidualBlock, [3, 4, 6, 3], num_classes, input_channels)


# 创建适用于更小输入尺寸的ResNet变体
class SmallResNet(nn.Module):
    """改进的小型ResNet模型，适用于32x32的小图像"""
    
    def __init__(self, num_classes=NUM_CLASSES, input_channels=3):
        super(SmallResNet, self).__init__()
        self.in_channels = 32  # 从较小的通道数开始
        
        # 初始层 - 更小的卷积核
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, 
                               stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        
        # 残差层 - 减少层数和通道数
        self.layer1 = self._make_layer(32, 2)
        self.layer2 = self._make_layer(64, 2, stride=2)
        self.layer3 = self._make_layer(128, 2, stride=2)
        
        # 全局平均池化和全连接层
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(128, num_classes)
        
    def _make_layer(self, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
            
        layers = []
        layers.append(ResidualBlock(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels
        
        for _ in range(1, blocks):
            layers.append(ResidualBlock(self.in_channels, out_channels))
            
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        
        return x


def small_resnet(num_classes=NUM_CLASSES, input_channels=3):
    """返回适用于小图像(32x32)的小型ResNet"""
    return SmallResNet(num_classes, input_channels) 