# 在EAIDK-610上部署金相组织分类模型

本文档提供了将训练好的金相组织分类模型部署到EAIDK-610开发板的完整步骤和故障排除指南。

## 1. 环境准备

### 1.1 开发板环境配置

首先，确保EAIDK-610上已安装必要的软件包：
cd 金相识别

```bash
# 激活测试环境
conda activate test

# 安装必要的包
pip install onnx==1.12.0 onnxruntime==1.12.1
pip install pillow matplotlib==3.5.2 numpy==1.23.1
pip install torchvision==0.13.1
```

### 1.2 确保PyTorch版本兼容

检查EAIDK-610上的PyTorch版本：

```bash
python -c "import torch; print('PyTorch版本:', torch.__version__)"
```

注意：EAIDK-610上通常运行PyTorch 2.4.1版本，而本地开发环境可能使用更新的版本。这可能导致兼容性问题，特别是在ONNX转换中。

## 2. 模型转换

### 2.1 在训练环境中转换模型

在将模型部署到EAIDK-610之前，需要将PyTorch模型转换为ONNX格式。

```bash
# 转换灰度图像模型（推荐参数设置）
python pth2onnx.py --model_path models_resnet/best_model.pth --onnx_path models_resnet/model.onnx --model_type resnet34 --grayscale --weights_only --use_cpu --opset_version 10

# 验证ONNX模型
python -c "import onnx; onnx.checker.check_model(onnx.load('models_resnet/model.onnx')); print('模型验证通过')"
```

**重要参数说明：**
- `--grayscale`：确保模型使用单通道输入（如果是用灰度图像训练的）
- `--weights_only`：仅加载模型权重，避免模型结构不兼容问题
- `--use_cpu`：强制使用CPU进行转换，避免设备不匹配问题
- `--opset_version 10`：使用较低的ONNX算子集版本，提高兼容性

### 2.2 将模型和代码传输到EAIDK-610

使用SCP、FTP或其他文件传输工具，将项目文件夹传输到EAIDK-610：

```bash
# 使用SCP传输（在本地计算机上执行）
scp -r 金相识别项目文件夹/ user@192.168.1.100:/home/user/projects/

# 或使用FinalShell等工具的文件传输功能
```

**推荐传输的文件和目录：**
- `models_resnet/model.onnx`：转换好的ONNX模型
- `onnx_predict_img.py`：ONNX模型推理脚本
- `onnx_predict_img_display.py`：支持直接显示的ONNX模型推理脚本
- `dataset/`：数据集目录（可选，用于测试）
- `prediction_results/`：确保此目录存在，用于保存结果

## 3. 在EAIDK-610上运行推理

### 3.1 连接到EAIDK-610

```bash
# 使用SSH连接到开发板
ssh user@192.168.1.100

# 如果需要使用X11转发（显示图形界面）
ssh -X user@192.168.1.100
```

### 3.2 激活环境并准备运行

```bash
# 激活环境
conda activate test

# 进入项目目录
cd /path/to/project

# 创建结果保存目录（如果不存在）
mkdir -p prediction_results
```

### 3.3 运行ONNX模型推理

#### 方法一：保存结果到文件（适用于无图形界面环境）

使用原始的`onnx_predict_img.py`脚本：

```bash
# 使用ASCII字符显示类别（解决中文字体问题）
python onnx_predict_img.py --model models_resnet/model.onnx --grayscale --img dataset/test/铁素体/1.0982_S460MC_04_0_0_aug_1.png --use_ascii
```

#### 方法二：直接显示结果（需要X11转发）

使用新的`onnx_predict_img_display.py`脚本：

```bash
# 直接显示预测结果（需要X11转发）
python onnx_predict_img_display.py --model models_resnet/model.onnx --grayscale --img dataset/test/铁素体/1.0982_S460MC_04_0_0_aug_1.png --display --use_ascii
```

#### 方法三：同时显示和保存结果

```bash
# 同时显示和保存预测结果
python onnx_predict_img_display.py --model models_resnet/model.onnx --grayscale --img dataset/test/铁素体/1.0982_S460MC_04_0_0_aug_1.png --display --save_result --use_ascii
```

#### 随机选择测试图像

```bash
# 随机选择测试图像并直接显示结果
python onnx_predict_img_display.py --model models_resnet/model.onnx --grayscale --random_test --display --use_ascii
生成总的测试
python batch_evaluate_model.py --grayscale --samples_per_class 100
```
python onnx_predict_img_display.py --model models_resnet/model.onnx --grayscale  --img dataset/test/铁素体/1.0982_S460MC_04_0_0_aug_1.png  --display --use_ascii
#### 批量测试

```bash
# 创建一个简单的批量测试脚本
echo '#!/bin/bash
for img in dataset/test/*/1*.png; do
  echo "处理图像: $img"
  python onnx_predict_img_display.py --model models_resnet/model.onnx --grayscale --img "$img" --save_result --use_ascii
  echo "------------------------------"
done' > batch_test.sh

# 添加执行权限并运行
chmod +x batch_test.sh
./batch_test.sh
```

### 3.4 查看生成的预测结果

在SSH终端中运行脚本后，有两种查看结果的方式：

**方式一：直接显示（使用`--display`参数）**
- 需要配置X11转发
- 结果会直接在图形窗口中显示
- 适合交互式分析单张图像

**方式二：保存后查看（使用`--save_result`参数）**
- 图像会自动保存到`prediction_results`目录中
- 适合批量处理或无图形界面环境

**查看保存结果的方法：**

1. **下载结果到本地查看**：
   ```bash
   # 在本地计算机上执行
   scp user@192.168.1.100:/path/to/project/prediction_results/* ./local_folder/
   ```

2. **使用命令行查看预测输出**：
   ```bash
   # 查看最近生成的图像文件
   ls -ltr prediction_results/
   ```

3. **如果配置了X11转发**：
   ```bash
   # 使用matplotlib查看图像
   python -c "import matplotlib.pyplot as plt; import matplotlib.image as mpimg; img=mpimg.imread('prediction_results/预测图像文件名.png'); plt.imshow(img); plt.show()"
   ```

## 4. 故障排除指南

### 4.1 中文字体问题

**症状**：运行时出现字体警告或中文显示为方框

**解决方案**：

1. **使用ASCII参数**：
   ```bash
   python onnx_predict_img_display.py --model models_resnet/model.onnx --grayscale --img path/to/image.png --use_ascii
   ```

2. **安装中文字体**：
   ```bash
   sudo apt-get update
   sudo apt-get install -y fonts-wqy-microhei fonts-wqy-zenhei xfonts-wqy
   fc-cache -fv
   
   # 查看可用字体
   fc-list :lang=zh
   ```

3. **修改脚本字体设置**：
   
   编辑`onnx_predict_img_display.py`文件，尝试使用不同的中文字体：
   ```python
   # 尝试其他中文字体
   plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei']
   ```

### 4.2 显示图像问题

**症状**：使用`--display`参数但无法显示图像

**解决方案**：

1. **确认X11转发配置**：
   ```bash
   # 重新连接SSH，确保使用-X参数
   ssh -X user@192.168.1.100
   
   # 测试X11转发是否工作
   xeyes  # 如果显示了眼睛图形，则X11转发正常
   ```

2. **检查DISPLAY环境变量**：
   ```bash
   echo $DISPLAY
   # 应该显示类似 :0 或 localhost:10.0 的值
   ```

3. **如果无法配置X11转发**，请使用保存模式：
   ```bash
   python onnx_predict_img_display.py --model models_resnet/model.onnx --grayscale --img path/to/image.png --save_result
   ```

### 4.3 模型加载问题

**症状**：`No such file or directory`或`Invalid ONNX file`错误

**解决方案**：

1. **检查文件路径**：
   ```bash
   ls -l models_resnet/model.onnx
   ```

2. **重新转换模型**，尝试不同参数：
   ```bash
   # 使用更低的opset版本
   python pth2onnx.py --model_path models_resnet/best_model.pth --onnx_path models_resnet/model.onnx --model_type resnet34 --grayscale --weights_only --use_cpu --opset_version 9
   ```

3. **检查模型有效性**：
   ```bash
   python -c "import onnx; onnx.checker.check_model(onnx.load('models_resnet/model.onnx'))"
   ```

### 4.4 输入通道不匹配问题

**症状**：`Input shape does not match expected shape`或类似错误

**解决方案**：

1. **确认模型期望的输入通道**：
   ```bash
   python -c "import onnx; model = onnx.load('models_resnet/model.onnx'); print('输入形状:', [i.type.tensor_type.shape.dim for i in model.graph.input])"
   ```

2. **确保使用正确的参数**：
   - 如果模型使用灰度图像训练，确保使用`--grayscale`参数
   - 如果模型使用彩色图像训练，不要使用`--grayscale`参数

### 4.5 内存不足问题

**症状**：`CUDA out of memory`或进程被杀死

**解决方案**：

1. **减小批处理大小**
2. **使用CPU进行推理**：
   ```bash
   export CUDA_VISIBLE_DEVICES=""  # 禁用GPU
   ```
3. **减小图像尺寸**：
   ```bash
   python onnx_predict_img_display.py --model models_resnet/model.onnx --grayscale --img_size 16 --img path/to/image.png
   ```

## 5. 性能优化

### 5.1 使用ONNX Runtime优化选项

修改`onnx_predict_img_display.py`中的模型加载代码：

```python
import onnxruntime as ort

# 创建优化配置
sess_options = ort.SessionOptions()
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess_options.enable_profiling = False  # 禁用分析以提高速度
sess_options.intra_op_num_threads = 4  # 调整线程数

# 加载模型
ort_session = ort.InferenceSession(args.model, sess_options)
```

### 5.2 批处理推理

修改脚本以支持批处理推理，提高吞吐量：

```python
def batch_inference(model_path, img_folder, batch_size=8):
    # 实现批处理推理逻辑...
    pass
```

### 5.3 模型量化

```bash
# 安装量化工具
pip install onnxruntime-tools

# 量化模型（仅用于CPU推理）
python -m onnxruntime_tools.quantize_onnx --input models_resnet/model.onnx --output models_resnet/model_quantized.onnx --quantization_mode IntegerOps
```

## 6. 最佳实践和建议

1. **推理脚本参数**：
   - 为脚本添加更多参数以增加灵活性
   - 例如：`--confidence_threshold`、`--batch_size`等

2. **结果可视化**：
   - 保存更详细的预测结果日志
   - 生成更美观的可视化效果

3. **模型版本管理**：
   - 为不同版本的模型使用明确的命名
   - 记录每个模型的性能指标

4. **常规维护**：
   - 定期检查和更新依赖包
   - 监控磁盘空间使用情况
   - 备份重要的模型和结果

## 7. 参考资料

- [ONNX Runtime文档](https://onnxruntime.ai/)
- [EAIDK-610开发文档](https://www.embedded-ai.cn)
- [Matplotlib中文显示问题](https://matplotlib.org/stable/tutorials/text/text_intro.html) 