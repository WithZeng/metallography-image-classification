#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
模型信息工具 - 用于分析ONNX模型结构和信息
此脚本可以帮助查看ONNX模型的基本信息，确认模型来源和结构
"""

import os
import argparse
import numpy as np
import onnx
import onnxruntime as ort
from pprint import pprint


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='ONNX模型信息分析工具')
    parser.add_argument('--model', type=str, default='models_resnet/model.onnx', 
                        help='ONNX模型路径')
    parser.add_argument('--detail', action='store_true',
                        help='是否显示详细信息')
    return parser.parse_args()


def analyze_onnx_model(model_path, show_details=False):
    """分析ONNX模型信息"""
    print(f"\n{'='*20} ONNX模型信息 {'='*20}")
    
    # 1. 检查文件是否存在
    if not os.path.exists(model_path):
        print(f"错误: 模型文件 {model_path} 不存在!")
        return
    
    # 2. 加载模型
    try:
        model = onnx.load(model_path)
        print(f"✓ 成功加载ONNX模型: {model_path}")
        print(f"✓ 模型文件大小: {os.path.getsize(model_path) / (1024*1024):.2f} MB")
    except Exception as e:
        print(f"✗ 加载模型失败: {e}")
        return
    
    # 3. 检查模型
    try:
        onnx.checker.check_model(model)
        print("✓ 模型结构验证通过")
    except Exception as e:
        print(f"✗ 模型结构验证失败: {e}")
    
    # 4. 获取模型基本信息
    ir_version = model.ir_version
    opset_imports = [opset.version for opset in model.opset_import]
    producer_name = model.producer_name if hasattr(model, 'producer_name') else "未知"
    producer_version = model.producer_version if hasattr(model, 'producer_version') else "未知"
    
    print(f"✓ IR版本: {ir_version}")
    print(f"✓ OpSet版本: {opset_imports}")
    print(f"✓ 生成器: {producer_name} {producer_version}")
    
    # 5. 获取输入输出信息
    graph = model.graph
    inputs = graph.input
    outputs = graph.output
    
    print("\n--- 输入信息 ---")
    for i, input_data in enumerate(inputs):
        input_shape = []
        for dim in input_data.type.tensor_type.shape.dim:
            if dim.dim_param:
                input_shape.append(dim.dim_param)
            else:
                input_shape.append(dim.dim_value)
        print(f"输入 {i+1}: {input_data.name}, 形状: {input_shape}")
    
    print("\n--- 输出信息 ---")
    for i, output in enumerate(outputs):
        output_shape = []
        for dim in output.type.tensor_type.shape.dim:
            if dim.dim_param:
                output_shape.append(dim.dim_param)
            else:
                output_shape.append(dim.dim_value)
        print(f"输出 {i+1}: {output.name}, 形状: {output_shape}")
    
    # 6. 使用ONNX Runtime获取更多信息
    try:
        session = ort.InferenceSession(model_path)
        input_names = [input.name for input in session.get_inputs()]
        output_names = [output.name for output in session.get_outputs()]
        
        providers = session.get_providers()
        
        print("\n--- 推理信息 ---")
        print(f"可用执行提供程序: {providers}")
        
        # 显示各层信息
        if show_details:
            print("\n--- 模型结构摘要 ---")
            nodes = model.graph.node
            print(f"模型包含 {len(nodes)} 个操作节点")
            
            # 操作类型统计
            op_types = {}
            for node in nodes:
                op_type = node.op_type
                op_types[op_type] = op_types.get(op_type, 0) + 1
            
            print("\n操作类型统计:")
            for op_type, count in sorted(op_types.items()):
                print(f"- {op_type}: {count}")
            
            # 显示第一个卷积层信息
            conv_nodes = [node for node in nodes if node.op_type == "Conv"]
            if conv_nodes:
                print("\n第一个卷积层信息:")
                first_conv = conv_nodes[0]
                print(f"名称: {first_conv.name}")
                print(f"输入: {first_conv.input}")
                print(f"输出: {first_conv.output}")
                for attr in first_conv.attribute:
                    print(f"属性 {attr.name}: {attr.i if attr.HasField('i') else attr.ints}")
            
            # 分析网络结构
            print("\n--- 网络结构分析 ---")
            
            # 获取所有层名称
            all_nodes_names = [node.name for node in nodes]
            
            # 识别ResNet特征 - 检查是否有downsample层 (这是ResNet的特征)
            downsample_nodes = [node for node in nodes if "downsample" in node.name]
            if downsample_nodes:
                print("✓ 检测到残差连接的下采样层，这是ResNet结构特征")
                print(f"✓ 下采样层数量: {len(downsample_nodes)//2}")  # 每个下采样通常有Conv+BN两个节点
            
            # 识别残差模块数量
            res_blocks = set()
            for node in nodes:
                if "layer" in node.name:
                    # 尝试提取层和块信息 (例如 layer1.0, layer2.1 等)
                    parts = node.name.split('/')
                    for part in parts:
                        if part.startswith('layer') and '.' in part:
                            layer_block = '.'.join(part.split('.')[:2])  # 取 "layerX.Y"
                            res_blocks.add(layer_block)
            
            # 按层级整理残差块
            layer_blocks = {}
            for block in sorted(res_blocks):
                layer_name = block.split('.')[0]  # "layerX"
                if layer_name not in layer_blocks:
                    layer_blocks[layer_name] = []
                block_id = int(block.split('.')[1])
                if block_id not in layer_blocks[layer_name]:
                    layer_blocks[layer_name].append(block_id)
            
            # 打印每层的残差块数量
            print("\n残差块分析:")
            for layer_name, blocks in layer_blocks.items():
                print(f"- {layer_name}: 检测到 {len(blocks)} 个残差块")
            
            # 根据残差块的数量和分布识别模型
            if "layer1" in layer_blocks and "layer4" in layer_blocks:
                if len(layer_blocks.get("layer1", [])) == 2 and len(layer_blocks.get("layer2", [])) == 2 and \
                   len(layer_blocks.get("layer3", [])) == 2 and len(layer_blocks.get("layer4", [])) == 2:
                    print("\n✓ 模型结构匹配 ResNet18")
                elif len(layer_blocks.get("layer1", [])) == 3 and len(layer_blocks.get("layer2", [])) == 4 and \
                     len(layer_blocks.get("layer3", [])) == 6 and len(layer_blocks.get("layer4", [])) == 3:
                    print("\n✓ 模型结构匹配 ResNet34")
                else:
                    print("\n? 模型结构类似ResNet，但可能是自定义变体")
                    print(f"  层结构: {', '.join([f'{k}:{len(v)}' for k, v in layer_blocks.items()])}")
            
            # 查找最终输出层
            output_layers = [node for node in nodes if node.op_type == "Gemm"]
            if output_layers:
                output_layer = output_layers[-1]
                print(f"\n输出层: {output_layer.name}")
                output_shape = []
                for output in output_layer.output:
                    for node_output in model.graph.output:
                        if output == node_output.name:
                            for dim in node_output.type.tensor_type.shape.dim:
                                if dim.dim_param:
                                    output_shape.append(dim.dim_param)
                                else:
                                    output_shape.append(dim.dim_value)
                            break
                if output_shape and output_shape[-1] == 8:
                    print(f"✓ 输出层有 8 个单元，匹配金相 8 类分类任务")
            
            # 尝试确定输入通道数（灰度或彩色）
            first_layer = conv_nodes[0] if conv_nodes else None
            if first_layer:
                input_shape = []
                for inp in first_layer.input:
                    for node_input in model.graph.input:
                        if inp == node_input.name:
                            for dim in node_input.type.tensor_type.shape.dim:
                                if dim.dim_param:
                                    input_shape.append(dim.dim_param)
                                else:
                                    input_shape.append(dim.dim_value)
                            break
                if len(input_shape) >= 4:
                    channels = input_shape[1]
                    if channels == 1:
                        print("✓ 输入通道为 1，模型使用灰度图像作为输入")
                    elif channels == 3:
                        print("✓ 输入通道为 3，模型使用彩色图像作为输入")
                    else:
                        print(f"? 输入通道为 {channels}，这是一个不常见的配置")
            
            # 查找权重和激活函数名称的特征
            print("\n其他特征:")
            batch_norm_nodes = [node for node in nodes if node.op_type == "BatchNormalization"]
            if batch_norm_nodes:
                print(f"✓ 使用批归一化层: {len(batch_norm_nodes)} 个")
            
            dropout_nodes = [node for node in nodes if "dropout" in node.name.lower()]
            if dropout_nodes:
                print(f"✓ 使用Dropout层: {len(dropout_nodes)} 个")
            
            relu_nodes = [node for node in nodes if node.op_type == "Relu"]
            if relu_nodes:
                print(f"✓ 使用ReLU激活: {len(relu_nodes)} 个")
            
            # 检查模型是否使用了预训练权重（通常难以直接从ONNX确定）
            initializers_count = len(model.graph.initializer)
            print(f"\n权重数量: {initializers_count}")
        
        print("\n--- 推理示例 ---")
        print("使用以下命令运行推理:")
        print(f"python onnx_predict_img.py --model {model_path} --grayscale --img your_image.png")
        
    except Exception as e:
        print(f"获取详细模型信息时出错: {e}")
    
    print(f"\n{'='*50}")
    

def main():
    """主函数"""
    args = parse_args()
    analyze_onnx_model(args.model, args.detail)


if __name__ == "__main__":
    main() 