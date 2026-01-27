#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MedDG 数据集编码统一脚本
功能：将所有 pickle 文件统一转换为 UTF-8 编码，防止乱码
"""

import pickle
import os
import shutil
from typing import Any

# 源目录和目标目录 (请根据实际数据位置修改)
SOURCE_DIR = os.environ.get("MEDDG_SOURCE_DIR", "./raw_data/MedDG")
OUTPUT_DIR = os.environ.get("MEDDG_OUTPUT_DIR", "./output/MedDG_UTF8")


def ensure_utf8_string(s: str) -> str:
    """确保字符串是有效的 UTF-8 编码"""
    if isinstance(s, bytes):
        # 尝试多种编码解码
        for encoding in ['utf-8', 'gbk', 'gb2312', 'gb18030', 'latin-1']:
            try:
                return s.decode(encoding)
            except (UnicodeDecodeError, AttributeError):
                continue
        # 如果都失败，使用 errors='replace' 强制解码
        return s.decode('utf-8', errors='replace')
    elif isinstance(s, str):
        # 已经是字符串，确保可以编码为 UTF-8
        try:
            s.encode('utf-8')
            return s
        except UnicodeEncodeError:
            return s.encode('utf-8', errors='replace').decode('utf-8')
    return s


def recursive_convert(obj: Any) -> Any:
    """递归转换所有字符串为 UTF-8"""
    if isinstance(obj, bytes):
        return ensure_utf8_string(obj)
    elif isinstance(obj, str):
        return ensure_utf8_string(obj)
    elif isinstance(obj, dict):
        return {recursive_convert(k): recursive_convert(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [recursive_convert(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(recursive_convert(item) for item in obj)
    elif isinstance(obj, set):
        return {recursive_convert(item) for item in obj}
    else:
        return obj


def process_pickle_file(src_path: str, dst_path: str) -> dict:
    """处理单个 pickle 文件"""
    result = {
        'src': os.path.basename(src_path),
        'success': False,
        'message': ''
    }

    try:
        # 读取原始数据（尝试多种编码）
        data = None
        for encoding in ['utf-8', 'latin-1', 'gbk']:
            try:
                with open(src_path, 'rb') as f:
                    data = pickle.load(f, encoding=encoding)
                break
            except Exception:
                continue

        if data is None:
            # 最后尝试 bytes 模式
            with open(src_path, 'rb') as f:
                data = pickle.load(f)

        # 递归转换所有字符串
        converted_data = recursive_convert(data)

        # 使用 protocol 4 和 UTF-8 友好的方式保存
        with open(dst_path, 'wb') as f:
            pickle.dump(converted_data, f, protocol=4)

        # 验证保存的文件
        with open(dst_path, 'rb') as f:
            verify_data = pickle.load(f)

        data_len = len(verify_data) if hasattr(verify_data, '__len__') else 'N/A'
        result['success'] = True
        result['message'] = f'OK - Type: {type(verify_data).__name__}, Length: {data_len}'

    except Exception as e:
        result['message'] = f'Error: {str(e)}'

    return result


def main():
    print("=" * 60)
    print("MedDG 数据集编码统一脚本")
    print("=" * 60)
    print(f"源目录: {SOURCE_DIR}")
    print(f"输出目录: {OUTPUT_DIR}")
    print("-" * 60)

    # 创建输出目录
    if os.path.exists(OUTPUT_DIR):
        print(f"清理已存在的输出目录...")
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR)
    print(f"已创建输出目录: {OUTPUT_DIR}")
    print("-" * 60)

    # 获取所有 pickle 文件
    pk_files = [f for f in os.listdir(SOURCE_DIR) if f.endswith('.pk')]
    print(f"找到 {len(pk_files)} 个 pickle 文件")
    print("-" * 60)

    # 处理每个文件
    success_count = 0
    fail_count = 0

    for pk_file in sorted(pk_files):
        src_path = os.path.join(SOURCE_DIR, pk_file)
        dst_path = os.path.join(OUTPUT_DIR, pk_file)

        print(f"处理: {pk_file}...", end=" ")
        result = process_pickle_file(src_path, dst_path)

        if result['success']:
            print(f"✓ {result['message']}")
            success_count += 1
        else:
            print(f"✗ {result['message']}")
            fail_count += 1

    print("-" * 60)
    print(f"处理完成！成功: {success_count}, 失败: {fail_count}")
    print(f"输出目录: {OUTPUT_DIR}")
    print("=" * 60)

    # 显示输出目录内容
    print("\n输出文件列表:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        filepath = os.path.join(OUTPUT_DIR, f)
        size = os.path.getsize(filepath)
        print(f"  - {f} ({size:,} bytes)")


if __name__ == "__main__":
    main()
