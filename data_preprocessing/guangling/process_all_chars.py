#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
处理all_chars.json数据
保留ID、NodeCount、Title、InputText、Author字段
添加Context字段，包含nodes中所有FileName的汉字部分
"""

import json
import re
import os
from typing import List, Dict, Any

def extract_chinese_char(filename: str) -> str:
    """
    从文件名中提取汉字部分，去除阿拉伯数字和后缀名
    如果最后带"指"字但不是只有"指"，则去除"指"字
    例如: "從.emf" -> "從", "頭2.emf" -> "頭", "大指.emf" -> "大", "指.emf" -> "指"
    """
    # 去除文件扩展名
    name_without_ext = os.path.splitext(filename)[0]
    
    # 使用正则表达式提取汉字部分，去除阿拉伯数字
    chinese_chars = re.sub(r'[0-9]', '', name_without_ext)
    
    # 如果最后带"指"字但不是只有"指"，则去除"指"字
    if chinese_chars.endswith('指') and len(chinese_chars) > 1:
        chinese_chars = chinese_chars[:-1]  # 去除最后一个字符"指"
    
    return chinese_chars

def process_all_chars_data(input_file: str, output_file: str):
    """
    处理all_chars.json数据
    """
    print(f"开始处理文件: {input_file}")
    
    # 读取原始数据
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"原始数据包含 {len(data)} 条记录")
    
    # 处理数据
    processed_data = []
    
    for i, item in enumerate(data):
        if i % 1000 == 0:
            print(f"处理进度: {i}/{len(data)}")
        
        # 提取qchar信息
        qchar = item.get('qchar', {})
        nodes = item.get('nodes', [])
        
        # 构建Context字段 - 提取所有FileName的汉字部分
        context = []
        for node in nodes:
            filename = node.get('FileName', '')
            if filename:
                chinese_char = extract_chinese_char(filename)
                if chinese_char:  # 确保提取到有效字符
                    context.append(chinese_char)
        
        # 构建新的数据结构
        processed_item = {
            'ID': qchar.get('ID'),
            'NodeCount': qchar.get('NodeCount'),
            'Title': qchar.get('Title'),
            'InputText': qchar.get('InputText'),
            'Author': qchar.get('Author'),
            'Context': context
        }
        
        processed_data.append(processed_item)
    
    # 保存处理后的数据
    print(f"保存处理后的数据到: {output_file}")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(processed_data, f, ensure_ascii=False, indent=2)
    
    print(f"处理完成！共处理 {len(processed_data)} 条记录")
    
    # 显示前几条记录作为示例
    print("\n前3条处理后的记录示例:")
    for i, item in enumerate(processed_data[:3]):
        print(f"记录 {i+1}:")
        print(f"  ID: {item['ID']}")
        print(f"  Title: {item['Title']}")
        print(f"  Context: {item['Context']}")
        print()

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract public Guangling metadata fields from all_chars.json.")
    parser.add_argument("--input", required=True, help="Path to all_chars.json generated from Guangling Shenqi.")
    parser.add_argument("--output", required=True, help="Output path for processed metadata JSON.")
    args = parser.parse_args()

    process_all_chars_data(args.input, args.output)
