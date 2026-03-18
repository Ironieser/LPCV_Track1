# 图文检索 Pipeline 测试结果

## 运行环境
- Conda 环境：vlm (`/data/wangyang/sx/miniconda3/envs/vlm`)
- 数据集：sample/ (56 张图，211 条文本)
- 评估指标：Recall@10

## 测试结果

| 模型 | Recall@10 | 参数量 | 说明 |
|------|-----------|--------|------|
| **MobileCLIP-S2** | **0.8950** | 35.7M (img) + 63.4M (txt) | ✨ 最佳性能 |
| SigLIP | 0.8919 | google/siglip-base-patch16-224 | 表现优异 |
| CLIP | 0.8869 | openai/clip-vit-base-patch32 | 赛题基线（tokenizer符合要求）|
| SigLIP2 | 0.8719 | google/siglip2-base-patch16-224 | 样本数据较少影响 |
| DINOv3-CLIP | - | 需 gated 访问 | 需 HF token 权限 |

## 运行方法

```bash
# 激活环境
conda activate /data/wangyang/sx/miniconda3/envs/vlm

# 运行 pipeline
python run_retrieval.py --data_dir sample

# 自定义设备
python run_retrieval.py --data_dir sample --device cuda:0
```

## DINOv3-CLIP 配置

需要 Hugging Face 访问权限：
1. 访问 https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m
2. 申请访问
3. 配置 token：`export HF_TOKEN="your_token"`

## 数据格式说明

- `SampleDataset_Image_to_Textnums 1.csv`：图像 → text_nums 映射
- `SampleDataset_Textnums_to_Texts 1.csv`：text_nums → 文本内容映射
- `images/default/`：RGB 图像文件

## 注意事项

1. **CLIP tokenizer**：赛题要求 (1,77) 格式，CLIP 模型完全符合
2. **其他 tokenizer**：SigLIP/SigLIP2/MobileCLIP 使用各自 tokenizer 以保证正确编码
3. **DINOv3-CLIP**：使用 duriantaco/dinov3clip 适配器，将 DINOv3 映射到 CLIP 空间

## 最佳推荐

根据测试结果：
- **推荐首选**：MobileCLIP-S2（0.8950，快速且轻量）
- **稳定备选**：SigLIP（0.8919）
- **赛题基线**：CLIP（0.8869，tokenizer 完全符合要求）
