# 导入工具包
import torch
import os
import argparse
from improved_model import small_resnet, resnet18, resnet34

def parse_args():
    parser = argparse.ArgumentParser(description='将PyTorch模型转换为ONNX格式')
    parser.add_argument('--model_path', type=str, default='models_resnet/best_model.pth', help='PyTorch模型路径')
    parser.add_argument('--onnx_path', type=str, default='models_resnet/model.onnx', help='输出的ONNX模型路径')
    parser.add_argument('--model_type', type=str, default='resnet34', choices=['small_resnet', 'resnet18', 'resnet34'], help='模型类型')
    parser.add_argument('--grayscale', action='store_true', help='是否使用灰度图像作为输入')
    parser.add_argument('--img_size', type=int, default=32, help='输入图像大小')
    parser.add_argument('--weights_only', action='store_true', help='仅加载权重而不是整个模型')
    parser.add_argument('--use_cpu', action='store_true', help='强制使用CPU进行转换')
    parser.add_argument('--opset_version', type=int, default=11, help='ONNX opset版本')
    return parser.parse_args()

def main():
    # 解析命令行参数
    args = parse_args()
    
    # 检查模型文件是否存在
    if not os.path.exists(args.model_path):
        print(f"错误：模型文件 {args.model_path} 不存在")
        return
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(args.onnx_path), exist_ok=True)
    
    # 设置设备
    device = torch.device("cpu") if args.use_cpu else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 设置输入通道数
    input_channels = 1 if args.grayscale else 3
    print(f"输入通道数: {input_channels}")
    
    # 创建模型实例
    print(f"创建 {args.model_type} 模型...")
    if args.model_type == 'small_resnet':
        model = small_resnet(num_classes=8, input_channels=input_channels)
    elif args.model_type == 'resnet18':
        model = resnet18(num_classes=8, input_channels=input_channels)
    elif args.model_type == 'resnet34':
        model = resnet34(num_classes=8, input_channels=input_channels)
    
    # 加载模型权重
    print(f"加载模型权重从 {args.model_path}...")
    
    # 处理PyTorch安全警告
    try:
        # 先加载到CPU，确保类型一致
        state_dict = torch.load(args.model_path, map_location='cpu')
        if args.weights_only:
            model.load_state_dict(state_dict)
        else:
            model.load_state_dict(state_dict)
    except Exception as e:
        print(f"加载模型时出错: {e}")
        print("尝试使用不安全的加载方式...")
        try:
            # 使用不安全的加载方式
            state_dict = torch.load(args.model_path, map_location='cpu', weights_only=True)
            model.load_state_dict(state_dict)
        except Exception as e:
            print(f"加载模型失败: {e}")
            return
    
    # 将模型移动到指定设备并设置为评估模式
    model = model.to(device)
    model.eval()
    
    # 创建示例输入
    img_size = args.img_size
    dummy_input = torch.randn(1, input_channels, img_size, img_size).to(device)
    
    # 导出为ONNX模型
    print(f"导出ONNX模型到 {args.onnx_path}...")
    try:
        torch.onnx.export(
            model,
            dummy_input,
            args.onnx_path,
            verbose=True,  # 设置为True以显示详细信息
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
            opset_version=args.opset_version
        )
        
        print(f"ONNX模型导出完成！")
    except Exception as e:
        print(f"导出ONNX模型失败: {e}")
        print("\n尝试调整输入尺寸...")
        
        # 尝试不同的输入尺寸
        for size in [64, 128, 224]:
            try:
                print(f"尝试输入尺寸: {size}x{size}")
                dummy_input = torch.randn(1, input_channels, size, size).to(device)
                torch.onnx.export(
                    model,
                    dummy_input,
                    args.onnx_path,
                    verbose=True,
                    input_names=['input'],
                    output_names=['output'],
                    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},
                    opset_version=args.opset_version
                )
                print(f"使用输入尺寸 {size}x{size} 成功导出ONNX模型！")
                break
            except Exception as e:
                print(f"尝试输入尺寸 {size}x{size} 失败: {e}")
    
    # 验证ONNX模型
    if os.path.exists(args.onnx_path):
        try:
            import onnx
            # 读取onnx模型
            onnx_model = onnx.load(args.onnx_path)
            # 检查模型格式是否正确
            onnx.checker.check_model(onnx_model)
            print("ONNX模型验证通过，导出成功！")
        except ImportError:
            print("未安装onnx包，无法验证模型。请使用 'pip install onnx' 安装后再验证。")
        except Exception as e:
            print(f"ONNX模型验证失败: {e}")
    else:
        print(f"ONNX模型文件 {args.onnx_path} 不存在，导出失败。")

if __name__ == "__main__":
    main() 