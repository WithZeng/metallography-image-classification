# 导入相关的包
import os
import random
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import onnxruntime
from PIL import Image
from torchvision import transforms
import matplotlib
# 使用Agg后端，不需要图形界面
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib as mpl

# 设置中文字体支持
try:
    # 尝试多种可能的中文字体
    font_list = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'AR PL UMing CN', 'AR PL UKai CN', 
                'STSong', 'STFangsong', 'FangSong', 'KaiTi', 'SimSun', 'NSimSun', 'DengXian']
    
    font_found = False
    for font in font_list:
        try:
            plt.rcParams['font.sans-serif'] = [font]
            # 测试字体是否可用
            mpl.font_manager.findfont(mpl.font_manager.FontProperties(family=plt.rcParams['font.sans-serif'][0]))
            font_found = True
            print(f"使用字体: {font}")
            break
        except Exception:
            continue
    
    if not font_found:
        print("警告: 未找到合适的中文字体，中文可能无法正确显示")
        # 使用默认字体，不抛出警告
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
        
    plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号
except Exception as e:
    print(f"字体设置错误: {e}")
    print("继续执行但中文可能无法正确显示")

# 金相组织类别映射
# 注意：确保索氏体和托氏体的顺序与训练时一致
CLASS_MAPPING = {
    0: '铁素体',
    1: '珠光体',
    2: '渗碳体',
    3: '奥氏体',
    4: '马氏体',
    5: '贝氏体',
    6: '托氏体',
    7: '索氏体'
}

# 将类别名称转换为ASCII字符串，避免中文显示问题
ASCII_CLASS_MAPPING = {
    0: 'Ferrite',
    1: 'Pearlite',
    2: 'Cementite',
    3: 'Austenite',
    4: 'Martensite',
    5: 'Bainite',
    6: 'Troostite',  # 修正：托氏体
    7: 'Sorbite'     # 修正：索氏体
}

def parse_args():
    parser = argparse.ArgumentParser(description='使用ONNX模型进行金相组织图像分类')
    parser.add_argument('--img', type=str, help='输入图像路径')
    parser.add_argument('--model', type=str, default='models_resnet/model.onnx', help='ONNX模型路径')
    parser.add_argument('--grayscale', action='store_true', help='是否使用灰度图像作为输入')
    parser.add_argument('--img_size', type=int, default=32, help='输入图像大小')
    parser.add_argument('--top_k', type=int, default=3, help='显示前K个预测结果')
    parser.add_argument('--random_test', action='store_true', help='随机选择测试图像')
    parser.add_argument('--save_result', action='store_true', default=True, help='保存预测结果图像')
    parser.add_argument('--output_dir', type=str, default='prediction_results', help='结果保存目录')
    parser.add_argument('--use_ascii', action='store_true', help='使用ASCII字符代替中文显示类别')
    return parser.parse_args()

def load_image(img_path, img_size, grayscale=False):
    """加载并预处理图像"""
    # 定义图像预处理
    transform_list = [
        transforms.Resize((img_size, img_size)),
    ]
    
    if grayscale:
        transform_list.append(transforms.Grayscale())
        
    transform_list.append(transforms.ToTensor())
    
    transform = transforms.Compose(transform_list)
    
    # 加载图像
    img = Image.open(img_path).convert('RGB')
    
    # 应用预处理
    img_tensor = transform(img)
    
    # 添加批次维度
    img_tensor = img_tensor.unsqueeze(0)
    
    return img, img_tensor.numpy()

def get_random_test_image(test_dir):
    """从测试目录随机选择一张图像"""
    # 获取所有类别目录
    class_dirs = [d for d in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, d))]
    
    if not class_dirs:
        raise ValueError(f"测试目录 {test_dir} 中未找到类别子目录")
    
    # 随机选择一个类别
    class_name = random.choice(class_dirs)
    class_dir = os.path.join(test_dir, class_name)
    
    # 获取该类别下的所有图像
    img_files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    
    if not img_files:
        raise ValueError(f"类别目录 {class_dir} 中未找到图像文件")
    
    # 随机选择一张图像
    img_file = random.choice(img_files)
    img_path = os.path.join(class_dir, img_file)
    
    # 获取真实标签
    for idx, name in CLASS_MAPPING.items():
        if name == class_name:
            true_label = idx
            break
    else:
        true_label = -1  # 未知类别
    
    return img_path, true_label

def visualize_prediction(img, predictions, true_label=None, save_path=None):
    """可视化预测结果"""
    # 创建图形
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    
    # 显示图像
    ax1.imshow(img)
    ax1.set_title('输入图像' + (f' (真实类别: {CLASS_MAPPING.get(true_label, "未知")})' if true_label is not None else ''))
    ax1.axis('off')
    
    # 显示预测结果
    class_names = [f"{CLASS_MAPPING.get(idx, f'类别 {idx}')} ({prob:.2%})" for idx, prob in predictions]
    probabilities = [prob for _, prob in predictions]
    
    y_pos = np.arange(len(class_names))
    
    ax2.barh(y_pos, probabilities, align='center')
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(class_names)
    ax2.invert_yaxis()  # 标签从上到下读
    ax2.set_xlabel('概率')
    ax2.set_title('预测结果')
    
    # 设置紧凑布局
    plt.tight_layout()
    
    # 保存或显示
    if save_path:
        plt.savefig(save_path)
        print(f"可视化结果已保存到 {save_path}")
    
    plt.show()

def main():
    args = parse_args()
    
    # 获取测试图像路径
    img_path = args.img
    true_label = None
    
    if args.random_test:
        # 随机选择测试图像
        test_dir = "dataset/test"
        class_dirs = [os.path.join(test_dir, d) for d in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, d))]
        random_class = random.choice(class_dirs)
        class_name = os.path.basename(random_class)
        true_label = class_name
        
        img_files = [f for f in os.listdir(random_class) if f.endswith('.png') or f.endswith('.jpg')]
        if not img_files:
            print(f"错误: 在 {random_class} 中未找到图像文件")
            return
        
        random_img = random.choice(img_files)
        img_path = os.path.join(random_class, random_img)
        print(f"随机选择的测试图像: {img_path}")
        print(f"真实类别: {class_name}")
    
    if img_path is None:
        print("错误: 请提供图像路径或使用 --random_test 参数")
        return
    
    # 加载图像
    try:
        image = Image.open(img_path)
    except Exception as e:
        print(f"加载图像失败: {e}")
        return
    
    # 预处理图像
    transform_list = [
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
    ]
    
    if args.grayscale and image.mode != 'L':
        transform_list.insert(0, transforms.Grayscale())
    
    transform = transforms.Compose(transform_list)
    input_tensor = transform(image).unsqueeze(0).numpy()
    
    # 加载ONNX模型
    try:
        print(f"加载ONNX模型 {args.model}...")
        # 注意: 当前ONNX模型是从ResNet18模型转换而来
        # 模型结构: 3层或1层(灰度) -> 64 -> 128 -> 256 -> 512 -> 8分类
        ort_session = onnxruntime.InferenceSession(args.model)
        
        # 执行推理
        print("执行推理...")
        ort_inputs = {'input': input_tensor}
        ort_output = ort_session.run(['output'], ort_inputs)[0]
        
        # 转换为PyTorch张量并应用softmax
        output_tensor = torch.tensor(ort_output)
        probabilities = F.softmax(output_tensor, dim=1)[0]
        
        # 获取前K个预测结果
        top_probs, top_indices = torch.topk(probabilities, min(args.top_k, len(CLASS_MAPPING)))
        
        # 显示结果
        print("\n推理结果:")
        class_map = ASCII_CLASS_MAPPING if args.use_ascii else CLASS_MAPPING
        for i, (prob, idx) in enumerate(zip(top_probs, top_indices)):
            print(f"{i+1}. {class_map[idx.item()]}: {prob.item()*100:.2f}%")
        
        # 可视化结果
        try:
            plt.figure(figsize=(10, 6))
            plt.subplot(1, 2, 1)
            plt.imshow(image, cmap='gray' if args.grayscale else None)
            plt.title("输入图像" if not args.use_ascii else "Input Image")
            plt.axis('off')
            
            # 显示预测结果条形图
            plt.subplot(1, 2, 2)
            predictions = [(idx.item(), prob.item()) for prob, idx in zip(top_probs, top_indices)]
            
            # 确保使用正确的类别映射
            class_map = ASCII_CLASS_MAPPING if args.use_ascii else CLASS_MAPPING
            
            # 根据概率从高到低排序类别名称
            class_names = [class_map[idx] for idx, _ in predictions]
            values = [prob for _, prob in predictions]
            
            y_pos = np.arange(len(class_names))
            plt.barh(y_pos, values, align='center')
            plt.yticks(y_pos, class_names)
            plt.xlabel('概率' if not args.use_ascii else 'Probability')
            plt.title('预测结果' if not args.use_ascii else 'Prediction Results')
            
            # 保存结果
            if args.save_result:
                os.makedirs(args.output_dir, exist_ok=True)
                base_img_name = os.path.basename(img_path).replace('/', '_').replace('\\', '_')
                save_path = os.path.join(args.output_dir, f"prediction_{base_img_name}")
                plt.tight_layout()
                plt.savefig(save_path)
                print(f"结果图像已保存至: {save_path}")
                
            plt.show()
        except Exception as e:
            print(f"可视化结果失败: {e}")
            
    except Exception as e:
        print(f"模型推理失败: {e}")

if __name__ == "__main__":
    main() 