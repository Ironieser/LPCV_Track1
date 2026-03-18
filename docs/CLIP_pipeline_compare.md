# CLIP-Base-32 两套 Pipeline 对比（为何结果不同）

同一模型 `openai/clip-vit-base-patch32`：
- **run_retrieval.py**（你的方法）：Recall@10 ≈ **0.8869**
- **run_official_baseline.py**（standard norm）：Recall@10 ≈ **0.8964**

差异来自**图像与文本预处理**，不是模型或评估公式。

---

## 1. 图像预处理

| 项目 | run_retrieval（HF CLIPProcessor） | run_official_baseline（standard） |
|------|-----------------------------------|-----------------------------------|
| 方式 | `processor(images=batch_img)` | 手动：resize(224,224) → /255 → (x-mean)/std |
| 几何 | **短边缩放到 224 + center_crop(224)**（保持比例后裁切） | **直接 resize 到 (224, 224)**（拉伸填满） |
| 归一化 | 同 mean/std | 同 mean/std |
| 依据 | HF `preprocessor_config.json`: `do_center_crop: true`, `size: 224` | 与官方 sample 一致：只改归一化，不改几何 |

影响：非正方形图在你这套里是“等比缩放 + 中心裁 224×224”，在 official 里是“拉成 224×224”。像素内容不同 → embedding 不同 → Recall 不同。

---

## 2. 文本预处理

| 项目 | run_retrieval | run_official_baseline |
|------|----------------|------------------------|
| 调用 | `processor(text=..., padding=True, truncation=True)` | `tokenizer(..., padding="max_length", max_length=77)` |
| 长度 | **按 batch 动态 padding**（每 batch 取该 batch 内最大长度） | **固定 77** |
| 结果 | 不同 batch 的序列长度可能为 50、77 等 | 全部 (N, 77) |

影响：通常较小（CLIP 按 EOS 位置取特征），但和 official/ONNX 的固定 77 不完全一致。

---

## 3. 评估

两者均为：embedding L2 归一化 → 相似度矩阵 → 每图 fractional Recall@10 → 取平均。**评估一致**。

---

## 4. 如何让两套结果一致

在 `run_retrieval.py` 中为 CLIP 增加与 official 对齐的选项（见下方实现）：

- 图像：**resize(224, 224) + (x/255 - mean)/std**（与 official standard 相同）
- 文本：**max_length=77、padding="max_length"**

使用该选项时，CLIP-Base-32 的 Recall@10 应与 `run_official_baseline.py --img_norm standard` 一致（约 0.8964）。
