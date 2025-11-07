#!/usr/bin/env python
# -*- coding: utf-8 -*-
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
import matplotlib.pyplot as plt
import matplotlib as mpl

def parse_args():
    parser = argparse.ArgumentParser(description='使用ONNX模型进行金相组织图像分类')
    parser.add_argument('--img', type=str, help='输入图像路径')
    parser.add_argument('--model', type=str, default='models_resnet/model.onnx', help='ONNX模型路径')
    parser.add_argument('--grayscale', action='store_true', help='是否使用灰度图像作为输入')
    parser.add_argument('--img_size', type=int, default=32, help='输入图像大小')
    parser.add_argument('--top_k', type=int, default=3, help='显示前K个预测结果')
    parser.add_argument('--random_test', action='store_true', help='随机选择测试图像')
    parser.add_argument('--save_result', action='store_true', help='保存预测结果图像')
    parser.add_argument('--display', action='store_true', help='直接显示预测结果图像')
    parser.add_argument('--output_dir', type=str, default='prediction_results', help='结果保存目录')
    parser.add_argument('--use_ascii', action='store_true', help='使用ASCII字符代替中文显示类别')
    return parser.parse_args()

# 金相组织类别映射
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
    6: 'Troostite',
    7: 'Sorbite'
}

def setup_fonts(use_ascii=False):
    """设置中文字体支持"""
    if use_ascii:
        # 使用ASCII模式时不需要设置中文字体
        return
        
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

def get_random_test_image(test_dir="dataset/test"):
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
    
    print(f"随机选择的测试图像: {img_path}")
    print(f"真实类别: {class_name}")
    
    return img_path, class_name

def main():
    args = parse_args()
    
    # 设置显示模式
    if args.display:
        # 使用默认后端，允许显示图像
        pass
    else:
        # 使用Agg后端，不需要图形界面
        matplotlib.use('Agg')
    
    # 设置字体
    setup_fonts(args.use_ascii)
    
    # 获取测试图像路径
    img_path = args.img
    true_label = None
    
    if args.random_test:
        # 随机选择测试图像
        img_path, true_label = get_random_test_image()
    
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
            class_names = [f"{class_map[idx]}" for idx, _ in predictions]
            values = [prob for _, prob in predictions]
            
            y_pos = np.arange(len(class_names))
            plt.barh(y_pos, values, align='center')
            plt.yticks(y_pos, class_names)
            plt.xlabel('概率' if not args.use_ascii else 'Probability')
            plt.title('预测结果' if not args.use_ascii else 'Prediction Results')
            plt.tight_layout()
            
            # 保存结果
            if args.save_result:
                os.makedirs(args.output_dir, exist_ok=True)
                base_img_name = os.path.basename(img_path).replace('/', '_').replace('\\', '_')
                save_path = os.path.join(args.output_dir, f"prediction_{base_img_name}")
                plt.savefig(save_path)
                print(f"结果图像已保存至: {save_path}")
                
            # 显示结果
            if args.display:
                plt.show()
                
        except Exception as e:
            print(f"可视化结果失败: {e}")
            
    except Exception as e:
        print(f"模型推理失败: {e}")

if __name__ == "__main__":
    main() 