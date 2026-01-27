# 数据集说明 (Data Directory)

本目录用于存放运行时所需的数据文件。由于数据文件体积较大，不包含在 Git 仓库中。

## 数据集构建流程

```
┌─────────────────────────────────────────────────────────────────────┐
│  第一阶段: 原始数据处理                                               │
│  ├── Chinese-medical-dialogue-data (792,099条)                      │
│  │   └── GB18030 CSV → UTF-8 CSV                                    │
│  ├── Zhongjing 仲景数据集 (8,613条)                                  │
│  │   └── JSON 多轮对话 → 平铺为单条记录                               │
│  └── MedDG 评测数据集                                                │
│      └── 混合编码 Pickle → UTF-8 Pickle                              │
└─────────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────────┐
│  第二阶段: 向量化入库                                                 │
│  ├── 文本向量化: 使用 Embedding 模型生成向量                          │
│  ├── 向量存储: 写入 Chroma 向量数据库                                 │
│  └── 索引构建: 构建 HNSW 近似最近邻索引                               │
└─────────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────────┐
│  最终产物: data/ 目录                                                 │
│  ├── chroma.sqlite3           # Chroma 向量数据库 (~3.9GB)           │
│  ├── <uuid>/                  # HNSW 向量索引 (~2.5GB)               │
│  │   ├── data_level0.bin      # 向量数据                             │
│  │   ├── header.bin           # 索引头信息                           │
│  │   ├── index_metadata.pickle                                       │
│  │   ├── length.bin                                                  │
│  │   └── link_lists.bin                                              │
│  ├── MedDG_UTF8/              # 评测数据集 (~108MB)                   │
│  └── ingest_progress.json     # 入库进度记录                          │
└─────────────────────────────────────────────────────────────────────┘
```

## 原始数据来源

### 1. Chinese-medical-dialogue-data
- **来源**: https://github.com/Toyhom/Chinese-medical-dialogue-data
- **数据量**: 792,099 条
- **格式**: CSV (GB18030 编码)
- **内容**: 单轮医疗问答，覆盖内科、外科、儿科、妇产科、男科、肿瘤科

### 2. Zhongjing (仲景)
- **来源**: 医疗对话数据集
- **数据量**: 8,613 条
- **格式**: JSON (UTF-8 编码)
- **内容**: 多轮对话，包含 history、instruction、output 字段

### 3. MedDG
- **用途**: 医疗对话生成评测
- **格式**: Pickle (.pk)
- **内容**: train/dev/test 数据划分，用于模型评测

## 数据处理脚本

处理脚本位于 `scripts/data_processing/`:

| 脚本 | 功能 |
|------|------|
| `merge_to_csv.py` | 合并多源数据为统一 CSV 格式 |
| `unify_encoding.py` | MedDG 数据集编码统一 (→ UTF-8) |
| `README.md` | 完整的数据处理流程文档 |

### 使用方法

```bash
# 1. 设置原始数据目录
export RAW_DATA_DIR=/path/to/raw_data

# 2. 运行数据合并脚本
python scripts/data_processing/merge_to_csv.py

# 3. 运行编码统一脚本
export MEDDG_SOURCE_DIR=/path/to/MedDG
python scripts/data_processing/unify_encoding.py

# 4. 运行向量化入库
python app/rag/ingest_kb.py
```

## 入库数据统计

| 科室 | 数量 | 占比 |
|------|------|------|
| 内科 | 259,752 | 32.4% |
| 妇产科 | 183,882 | 23.0% |
| 外科 | 122,498 | 15.3% |
| 男科 | 94,659 | 11.8% |
| 肿瘤科 | 75,715 | 9.5% |
| 儿科 | 55,948 | 7.0% |
| 其他 | 8,258 | 1.0% |
| **总计** | **800,712** | **100%** |

## 目录结构

```
data/
├── .gitkeep                    # Git 占位文件
├── README.md                   # 本文档
├── chroma.sqlite3              # Chroma 向量数据库 (需自行生成)
├── <uuid>/                     # HNSW 索引目录 (需自行生成)
├── MedDG_UTF8/                 # 评测数据集 (需自行准备)
└── ingest_progress.json        # 入库进度 (自动生成)
```

## 注意事项

1. **数据文件不包含在 Git 仓库中**，需要自行准备或生成
2. 向量数据库总大小约 **6.4GB**，请确保磁盘空间充足
3. 首次入库需要较长时间，支持断点续传
4. 评测数据集 MedDG_UTF8 需要单独下载和处理

## 相关文档

- [数据处理详细文档](../scripts/data_processing/README.md)
- [RAG 服务文档](../app/rag/README_RAG_SERVICE.md)
- [知识库摄入指南](../app/rag/README_GPU_INGEST.md)
