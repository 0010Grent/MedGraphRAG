#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
合并医疗对话数据为 CSV 格式
- Chinese-medical-dialogue-data: GB18030 CSV -> UTF-8 CSV
- Zhongjing: JSON -> CSV (多轮对话平铺分离：ask全患者/answer全医生)

处理逻辑：
- title: 优化后的首轮截取（去除无意义前缀、年龄性别、智能截断）
- ask: 所有患者发言拼接
- answer: 所有医生回复拼接
"""

import os
import re
import json
import csv
from pathlib import Path
from collections import defaultdict

# 路径配置 (请根据实际数据位置修改)
# 原始数据目录结构:
#   raw_data/
#   ├── Chinese-medical-dialogue-data/Data_数据/
#   └── Zhongjing/data/
RAW_DATA_DIR = Path(os.environ.get("RAW_DATA_DIR", "./raw_data"))
CMDD_DIR = RAW_DATA_DIR / "Chinese-medical-dialogue-data/Data_数据"
ZHONGJING_DIR = RAW_DATA_DIR / "Zhongjing/data"
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "./output/merged_csv"))

# 科室映射（统一科室名称）
DEPARTMENT_MAP = {
    # CMDD 子科室 -> 主科室
    "心血管科": "内科",
    "内分泌科": "内科",
    "消化内科": "内科",
    "呼吸内科": "内科",
    "神经内科": "内科",
    "肾内科": "内科",
    "血液科": "内科",
    "风湿免疫科": "内科",
    # 直接映射
    "内科": "内科",
    "外科": "外科",
    "儿科": "儿科",
    "妇产科": "妇产科",
    "男科": "男科",
    "肿瘤科": "肿瘤科",
    "五官科": "五官科",
    "中医科": "中医科",
    "整形美容": "整形美容",
    "皮肤性病科": "皮肤性病科",
    "皮肤科": "皮肤科",
    "传染病科": "传染病科",
    "传染科": "传染科",
    "家居健康": "家居健康",
    "心理科": "心理科",
}

# CMDD 文件夹名 -> 科室名
CMDD_FOLDER_MAP = {
    "IM_内科": "内科",
    "Surgical_外科": "外科",
    "Pediatric_儿科": "儿科",
    "OAGD_妇产科": "妇产科",
    "Andriatria_男科": "男科",
    "Oncology_肿瘤科": "肿瘤科",
}


def extract_title(text, max_len=50):
    """
    优化后的首轮截取：生成标题
    1. 去除无意义前缀（医生，你好，请问等）
    2. 保留年龄性别信息（医学诊断的重要特征）
    3. 智能截断（尽量在标点处断开）
    """
    if not text:
        return ""

    # 1. 去除无意义前缀
    prefixes = [
        '医生，', '医生,', '医生您好，', '医生你好，', '医生好，',
        '你好，', '你好,', '您好，', '您好,',
        '请问，', '请问,', '请问一下，',
        '我想问一下，', '我想咨询一下，', '我想请问，',
        '大夫，', '大夫,', '大夫您好，',
    ]
    for p in prefixes:
        if text.startswith(p):
            text = text[len(p):]
            break

    # 2. 去除首尾空白（保留年龄性别信息，与评测集格式一致）
    text = text.strip()

    if not text:
        return ""

    # 3. 智能截断
    if len(text) <= max_len:
        return text

    # 尝试在标点处截断
    punctuations = ['？', '?', '。', '！', '!', '，', ',', '；', ';']
    for punct in punctuations:
        idx = text[:max_len].rfind(punct)
        if idx > 15:  # 确保不会太短
            return text[:idx + 1]

    # 没找到合适的标点，直接截断
    return text[:max_len] + '...'


def is_greeting(text):
    """判断是否为客套话（无实质内容）"""
    greetings = [
        '谢谢', '感谢', '非常感谢', '好的', '好吧', '嗯嗯', '嗯',
        '明白了', '知道了', '了解了', '我知道了', '我明白了',
        '不客气', '祝您', '祝你', '早日康复', '保重',
        '再见', '拜拜', '麻烦您了', '辛苦了',
    ]
    text_clean = text.strip().rstrip('。！!，,')

    # 完全匹配客套话
    if text_clean in greetings:
        return True

    # 以客套话开头且长度较短
    for g in greetings:
        if text_clean.startswith(g) and len(text_clean) < 20:
            return True

    return False


def read_cmdd_csv(file_path):
    """读取 CMDD 的 CSV 文件（GB18030 编码）"""
    records = []
    # 尝试不同编码
    for encoding in ['gb18030', 'gbk', 'utf-8']:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    records.append({
                        'department': row.get('department', ''),
                        'title': row.get('title', ''),
                        'ask': row.get('ask', ''),
                        'answer': row.get('answer', ''),
                    })
            return records
        except (UnicodeDecodeError, UnicodeError):
            continue
    print(f"  警告: 无法读取文件 {file_path}")
    return []


def read_zhongjing_json(file_path):
    """
    读取 Zhongjing 的 JSON 文件
    处理逻辑（平铺分离）：
    - title: 首轮患者问题（优化后截取）
    - ask: 所有患者发言拼接
    - answer: 所有医生回复拼接
    """
    records = []
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    for item in data:
        # 获取科室（处理空值和 "nan" 字符串）
        dept = item.get('cate1', '') or item.get('cate2', '') or '未分类'
        if dept.lower() in ('nan', 'none', ''):
            dept = '未分类'
        dept = DEPARTMENT_MAP.get(dept, dept)

        # 获取多轮对话数据
        history = item.get('history', [])
        instruction = item.get('instruction', '')
        output = item.get('output', '')

        # 处理 output 为列表的情况（RLHF数据有多个候选回答，取第一个）
        if isinstance(output, list):
            output = output[0] if output else ''

        # 确保 instruction 和 output 是字符串
        if not isinstance(instruction, str):
            instruction = str(instruction) if instruction else ''
        if not isinstance(output, str):
            output = str(output) if output else ''

        # 收集所有患者发言和医生回复
        patient_messages = []
        doctor_messages = []

        # 处理历史对话
        for q, a in history:
            # 确保是字符串
            q = str(q) if q and not isinstance(q, str) else (q or '')
            a = str(a) if a and not isinstance(a, str) else (a or '')

            if q and not is_greeting(q):
                patient_messages.append(q.strip())
            if a and not is_greeting(a):
                doctor_messages.append(a.strip())

        # 处理最后一轮 (instruction/output)
        if instruction and not is_greeting(instruction):
            patient_messages.append(instruction.strip())
        if output and not is_greeting(output):
            doctor_messages.append(output.strip())

        # 跳过没有实质内容的记录
        if not patient_messages or not doctor_messages:
            continue

        # 生成 title：使用首轮患者问题
        first_question = patient_messages[0] if patient_messages else ''
        title = extract_title(first_question)

        # 生成 ask：所有患者发言拼接
        if len(patient_messages) == 1:
            ask = patient_messages[0]
        else:
            # 多轮时添加标记
            ask_parts = [f"【主诉】{patient_messages[0]}"]
            for i, msg in enumerate(patient_messages[1:], 1):
                ask_parts.append(f"【追问{i}】{msg}")
            ask = '\n'.join(ask_parts)

        # 生成 answer：所有医生回复拼接
        if len(doctor_messages) == 1:
            answer = doctor_messages[0]
        else:
            # 多轮时添加标记
            answer_parts = []
            for i, msg in enumerate(doctor_messages, 1):
                answer_parts.append(f"【回复{i}】{msg}")
            answer = '\n'.join(answer_parts)

        records.append({
            'department': dept,
            'title': title,
            'ask': ask,
            'answer': answer,
        })

    return records


def process_cmdd():
    """处理 Chinese-medical-dialogue-data"""
    print("处理 Chinese-medical-dialogue-data...")
    all_records = defaultdict(list)

    for folder_name, main_dept in CMDD_FOLDER_MAP.items():
        folder_path = CMDD_DIR / folder_name
        if not folder_path.exists():
            continue

        print(f"  处理文件夹: {folder_name}")
        for csv_file in folder_path.glob("*.csv"):
            print(f"    读取: {csv_file.name}")
            records = read_cmdd_csv(csv_file)
            for record in records:
                # 使用子科室或主科室
                sub_dept = record['department']
                dept = DEPARTMENT_MAP.get(sub_dept, main_dept)
                all_records[dept].append(record)

    return all_records


def process_zhongjing():
    """处理 Zhongjing 数据"""
    print("\n处理 Zhongjing...")
    all_records = defaultdict(list)

    for json_file in ZHONGJING_DIR.glob("*.json"):
        print(f"  读取: {json_file.name}")
        records = read_zhongjing_json(json_file)
        for record in records:
            dept = record['department']
            all_records[dept].append(record)

    return all_records


def merge_and_save(cmdd_records, zhongjing_records):
    """合并数据并保存为 CSV"""
    print("\n合并数据并保存...")

    # 创建输出目录
    OUTPUT_DIR.mkdir(exist_ok=True)

    # 获取所有科室
    all_depts = set(cmdd_records.keys()) | set(zhongjing_records.keys())

    stats = {
        'total': 0,
        'by_department': {},
        'by_source': {'Chinese-medical-dialogue-data': 0, 'Zhongjing': 0}
    }

    for dept in sorted(all_depts):
        cmdd_list = cmdd_records.get(dept, [])
        zhongjing_list = zhongjing_records.get(dept, [])

        all_data = cmdd_list + zhongjing_list
        if not all_data:
            continue

        # 保存 CSV
        output_file = OUTPUT_DIR / f"{dept}.csv"
        with open(output_file, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['department', 'title', 'ask', 'answer'])
            writer.writeheader()
            writer.writerows(all_data)

        # 统计
        stats['by_department'][dept] = {
            'count': len(all_data),
            'cmdd': len(cmdd_list),
            'zhongjing': len(zhongjing_list)
        }
        stats['total'] += len(all_data)
        stats['by_source']['Chinese-medical-dialogue-data'] += len(cmdd_list)
        stats['by_source']['Zhongjing'] += len(zhongjing_list)

        print(f"  {dept}: {len(all_data)} 条 (CMDD: {len(cmdd_list)}, Zhongjing: {len(zhongjing_list)})")

    # 保存统计信息
    stats_file = OUTPUT_DIR / "merge_stats.json"
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    return stats


def main():
    print("=" * 50)
    print("医疗对话数据合并工具 (CSV 格式)")
    print("=" * 50)

    # 处理两个数据源
    cmdd_records = process_cmdd()
    zhongjing_records = process_zhongjing()

    # 合并并保存
    stats = merge_and_save(cmdd_records, zhongjing_records)

    print("\n" + "=" * 50)
    print("合并完成!")
    print(f"总记录数: {stats['total']}")
    print(f"输出目录: {OUTPUT_DIR}")
    print("=" * 50)


if __name__ == "__main__":
    main()
