#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从final_matched_dataset.json生成GuangLing.json用于LLM训练
ID表示图片的序号，content中的内容填match_text
"""

import json
import os
from typing import List, Dict, Any

def generate_guangling_json(input_file: str, output_file: str):
    """
    从final_matched_dataset.json生成GuangLing.json用于LLM训练
    """
    print(f"开始处理文件: {input_file}")
    
    # 读取原始数据
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"原始数据包含 {len(data)} 条记录")
    
    # 生成LLM训练格式的数据
    training_data = []
    
    for i, item in enumerate(data):
        if i % 1000 == 0:
            print(f"处理进度: {i}/{len(data)}")
        
        # 提取ID和match_text
        char_id = item.get('ID')
        match_text = item.get('match_text', '')
        
        if char_id is not None and match_text:
            # 构建LLM训练格式的数据结构
            training_item = {
                "messages": [
                    {
                        "content": "<image>减字识别",
                        "role": "user"
                    },
                    {
                        "content": match_text,
                        "role": "assistant"
                    }
                ],
                "images": [
                    f"GuangLing/char_{char_id}.png"
                ]
            }
            
            training_data.append(training_item)
    
    # 保存生成的训练数据
    print(f"保存训练数据到: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(training_data, f, ensure_ascii=False, indent=2)
    
    print(f"处理完成！共生成 {len(training_data)} 条训练记录")
    
    # 显示前几条记录作为示例
    print("\n前3条生成的训练记录示例:")
    for i, item in enumerate(training_data[:3]):
        print(f"记录 {i+1}:")
        print(f"  ID: {item['images'][0].split('_')[1].split('.')[0]}")
        print(f"  Assistant回复: {item['messages'][1]['content']}")
        print(f"  图片路径: {item['images'][0]}")
        print()

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build LLaMA-Factory style image-text records from matched Guangling metadata.")
    parser.add_argument("--input", required=True, help="Path to final_matched_dataset.json.")
    parser.add_argument("--output", required=True, help="Output JSON path.")
    args = parser.parse_args()

    generate_guangling_json(args.input, args.output)
