# 图像-文本检索评测脚本

本目录包含多个脚本用于评测不同的视觉-语言模型在图像-文本检索任务上的性能。

## 🆕 新功能：详细结果保存

所有脚本现在会保存每张图像的详细检索结果，方便分析错误样本：
- 每张图像的 top-10 检索结果
- GT 标注信息
- 是否命中标记
- 相似度分数

结果保存在 `runs/` 目录，可用 `analyze_results.py` 分析。

## 脚本列表

### 1. `run_retrieval.py` - CLIP & SigLIP 系列
评测 CLIP 和 SigLIP 系列模型（共 9 种配置）

**包含模型：**
- CLIP: Base-32, Base-16, Large-14
- SigLIP: Base, Large, SO400M
- SigLIP2: Base, Large, SO400M

**依赖：**
```bash
pip install transformers torch torchvision pillow
```

**运行：**
```bash
python run_retrieval.py --data_dir sample --device cuda --log_dir logs --output_dir runs/clip_siglip
```

**输出：**
- `logs/retrieval_results_YYYYMMDD_HHMMSS.txt`: 日志文件
- `runs/clip_siglip/ModelName_YYYYMMDD_HHMMSS.jsonl`: 每个模型的详细结果
- `runs/clip_siglip/summary_YYYYMMDD_HHMMSS.csv`: 汇总 CSV

---

### 2. `run_mobileclip_retrieval.py` - MobileCLIP 系列
专门评测 MobileCLIP v1 和 v2 系列模型（共 11 种配置）

**包含模型：**
- MobileCLIP v1: S0, S1, S2, B, B-LT (5种)
- MobileCLIP2: S0, S2, B, S3, L, S4 (6种)

**依赖：**
```bash
# MobileCLIP v1 (必需)
pip install git+https://github.com/apple/ml-mobileclip.git

# MobileCLIP2 (必需)
pip install open-clip-torch

# 基础依赖
pip install torch torchvision pillow
```

**运行：**
```bash
python run_mobileclip_retrieval.py --data_dir sample --device cuda --log_dir logs --output_dir runs/mobileclip --batch_size 32
```

**输出：**
- `logs/mobileclip_results_YYYYMMDD_HHMMSS.txt`: 日志文件
- `runs/mobileclip/ModelName_YYYYMMDD_HHMMSS.jsonl`: 每个模型的详细结果
- `runs/mobileclip/summary_YYYYMMDD_HHMMSS.csv`: 汇总 CSV

**说明：**
- 如果未安装 `mobileclip`，MobileCLIP v1 系列会被跳过
- MobileCLIP2 可以在没有 `mobileclip` 的情况下运行，但会跳过 reparameterize 优化

---

### 3. `run_dinov3clip_retrieval.py` - DINOv3-CLIP
使用预训练的 DINOv3-CLIP adapter 进行检索

**依赖：**
```bash
pip install open-clip-torch transformers huggingface_hub
```

**运行：**
```bash
python run_dinov3clip_retrieval.py --ckpt dinov3clip/checkpoints/adapter.pt --data_dir sample --device cuda
```

**说明：**
- 需要 HF_TOKEN 访问 gated 的 DINOv3 模型
- Token 配置在 `local_config.py` 中

---

## 参数说明

所有脚本都支持以下常用参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data_dir` | `sample` | 数据集根目录 |
| `--img_csv` | `SampleDataset_Image_to_Textnums 1.csv` | 图像标注文件 |
| `--txt_csv` | `SampleDataset_Textnums_to_Texts 1.csv` | 文本标注文件 |
| `--device` | `cuda` (自动检测) | 运行设备 |
| `--log_dir` | `logs` | 日志保存目录 |
| `--output_dir` | `runs/...` | 详细结果保存目录 |
| `--batch_size` | `32` | batch size |

## 输出文件说明

### 1. 日志文件 (`logs/`)
- 实时运行日志
- 包含每个模型的 Recall@10
- 文本格式，易读

### 2. 详细结果 (`runs/`)
每个模型一个 JSONL 文件，每行一个 JSON 对象：

```json
{
  "image_name": "tiger.jpg",
  "gt_text_nums": [44, 45, 46],
  "gt_texts": [
    {"text_num": 44, "text": "A large cat...", "in_topk": true},
    {"text_num": 45, "text": "A tiger resting...", "in_topk": false},
    {"text_num": 46, "text": "Wild animal...", "in_topk": true}
  ],
  "retrieved_top_k": [
    {"rank": 1, "text_num": 44, "text": "...", "similarity": 0.856, "is_gt": true},
    {"rank": 2, "text_num": 89, "text": "...", "similarity": 0.812, "is_gt": false},
    ...
  ],
  "recall_at_k": 0.6667,
  "total_gt": 3,
  "hit_count": 2
}
```

### 3. 汇总 CSV (`runs/*/summary_*.csv`)
| Model | Recall@10 | Detail_File |
|-------|-----------|-------------|
| CLIP-Base-32 | 0.8869 | CLIP-Base-32_20260207_143022.jsonl |
| CLIP-Large-14 | 0.9100 | CLIP-Large-14_20260207_143045.jsonl |

## 日志输出

所有脚本都会将结果同时输出到：
1. **终端**：实时查看进度
2. **日志文件**：保存在 `logs/` 目录，文件名包含时间戳

日志文件示例：
- `logs/retrieval_results_20260207_143022.txt` (CLIP & SigLIP)
- `logs/mobileclip_results_20260207_143022.txt` (MobileCLIP)

## 数据集格式

脚本期望以下目录结构：

```
sample/
├── SampleDataset_Image_to_Textnums 1.csv
├── SampleDataset_Textnums_to_Texts 1.csv
└── images/
    └── default/
        ├── image1.jpg
        ├── image2.jpg
        └── ...
```

### CSV 格式

**Image_to_Textnums CSV:**
```csv
Image_names,Text_nums
image1.jpg,1;2;3
image2.jpg,4;5
```

**Textnums_to_Texts CSV:**
```csv
Text_nums,Unique_Texts
1,A dog playing in the park
2,A cat on the sofa
```

## 评测指标

所有脚本计算 **Recall@10**：
- 对每张图像，检索相似度最高的 10 条文本
- 如果至少一条 GT 文本在 top-10 中，算作命中
- Recall@10 = 命中的 GT 数量 / 该图 GT 总数（对所有图像平均）

## 常见问题

### Q: 显存不足怎么办？
A: 减小 `--batch_size`，或使用更小的模型（如 Base 版本替代 Large/SO400M）

### Q: MobileCLIP 系列报错 "No module named 'mobileclip'"？
A: 安装依赖：`pip install git+https://github.com/apple/ml-mobileclip.git`

### Q: DINOv3 报错 gated model？
A: 需要在 HuggingFace 申请访问 `facebook/dinov3-vitb16-pretrain-lvd1689m`，并配置 `local_config.py`

### Q: 可以只跑部分模型吗？
A: 可以编辑脚本开头的 `MODEL_CONFIGS` 字典，注释掉不需要的模型

## 性能参考

在 sample 数据集上（56 images, 211 texts）的参考结果：

| 模型系列 | Recall@10 范围 | 推理速度 |
|---------|---------------|----------|
| CLIP | 0.88 - 0.91 | 快 |
| SigLIP | 0.87 - 0.90 | 中 |
| SigLIP2 | 0.87 - 0.90 | 中 |
| MobileCLIP v1 | 0.86 - 0.89 | 很快 |
| MobileCLIP2 | 0.87 - 0.90 | 很快 |

注：Large/SO400M 版本准确率更高但速度较慢，适合追求精度；Base/Small 版本速度快，适合实时应用。
