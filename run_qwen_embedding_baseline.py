#!/usr/bin/env python3
"""
Qwen3-VL-Embedding baseline：图像-文本检索 Recall@10

使用 src.models.qwen3_vl_embedding 的 Qwen3VLEmbedder，输入格式与官方 example 一致：
  - 图像: {"image": 本地路径或 URL}
  - 文本: {"text": "..."}

依赖：本仓库需有 src/models/qwen3_vl_embedding.py（Qwen3VLEmbedder）。
模型默认使用 hf download 后的缓存路径，也可通过 --model_name_or_path 指定。
"""
import os
import sys
import csv
import argparse
import numpy as np
from datetime import datetime
import warnings

warnings.filterwarnings("ignore")

# 保证项目根在 path，以便 import scripts
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from retrieval_utils import save_retrieval_results, save_summary_csv


def parse_args():
    p = argparse.ArgumentParser(description="Qwen3-VL-Embedding 图像-文本检索 baseline")
    p.add_argument("--data_dir", type=str, default="sample")
    p.add_argument("--img_csv", type=str, default="SampleDataset_Image_to_Textnums 1.csv")
    p.add_argument("--txt_csv", type=str, default="SampleDataset_Textnums_to_Texts 1.csv")
    p.add_argument(
        "--model_name_or_path",
        type=str,
        default="/data/wangyang/sx/huggingface/hub/models--Qwen--Qwen3-VL-Embedding-2B/snapshots/2a50926d213628c727f38025982a76f655673f54",
        help="本地路径或 HF 模型 id；默认使用 hf download 后的缓存路径",
    )
    p.add_argument("--log_dir", type=str, default="logs")
    p.add_argument("--output_dir", type=str, default="runs/qwen_embedding")
    p.add_argument("--image_batch_size", type=int, default=8, help="图像编码 batch 大小，防 OOM")
    p.add_argument("--text_batch_size", type=int, default=32, help="文本编码 batch 大小")
    return p.parse_args()


def load_csvs(data_dir, img_csv, txt_csv):
    img_path = os.path.join(data_dir, img_csv)
    txt_path = os.path.join(data_dir, txt_csv)
    image_to_textnums = []
    with open(img_path, "r", encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        for row in r:
            name = row["Image_names"].strip()
            nums = [int(x.strip()) for x in row["Text_nums"].strip().split(";")]
            image_to_textnums.append((name, nums))
    num_to_text = {}
    with open(txt_path, "r", encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        for row in r:
            num = int(row["Text_nums"].strip())
            num_to_text[num] = row["Unique_Texts"].strip()
    all_text_nums = sorted(num_to_text.keys())
    all_texts = [num_to_text[n] for n in all_text_nums]
    return image_to_textnums, num_to_text, all_text_nums, all_texts


def get_image_paths(data_dir, image_names):
    img_dir = os.path.join(data_dir, "images", "default")
    return [os.path.abspath(os.path.join(img_dir, name)) for name in image_names]


def recall_at_k(sim, image_to_gt_text_indices, k=10):
    n_img = sim.shape[0]
    rec_sum, n_valid = 0.0, 0
    for i in range(n_img):
        total_gt = len(image_to_gt_text_indices[i])
        if total_gt == 0:
            continue
        topk = np.argsort(-sim[i])[:k]
        hit = len(image_to_gt_text_indices[i] & set(topk.tolist()))
        rec_sum += hit / total_gt
        n_valid += 1
    return rec_sum / n_valid if n_valid else 0.0


def main():
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(args.log_dir, f"qwen_embedding_baseline_{timestamp}.txt")
    run_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(run_dir, exist_ok=True)

    def log_print(msg):
        print(msg)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log_print("=" * 70)
    log_print("Qwen3-VL-Embedding 图像-文本检索 Baseline")
    log_print("=" * 70)
    log_print(f"数据目录: {args.data_dir}")
    log_print(f"模型: {args.model_name_or_path}")
    log_print(f"结果目录: {run_dir}")
    log_print("")

    import torch

    # 导入 Qwen embedder（src.models）
    try:
        from src.models.qwen3_vl_embedding import Qwen3VLEmbedder
    except ImportError as e:
        log_print("❌ 无法导入 Qwen3VLEmbedder。请确保本仓库存在 src/models/qwen3_vl_embedding.py。")
        log_print(f"   错误: {e}")
        return

    # 加载数据
    log_print("加载数据集...")
    image_to_textnums, num_to_text, all_text_nums, all_texts = load_csvs(
        args.data_dir, args.img_csv, args.txt_csv
    )
    image_names = [x[0] for x in image_to_textnums]
    num_to_idx = {n: i for i, n in enumerate(all_text_nums)}
    image_to_gt_indices = [
        set(num_to_idx[n] for n in nums if n in num_to_idx)
        for _, nums in image_to_textnums
    ]
    image_paths = get_image_paths(args.data_dir, image_names)
    log_print(f"图像数: {len(image_paths)}, 文本数: {len(all_texts)}")
    log_print("")

    # 初始化模型（与 example 一致）
    log_print(f"加载模型: {args.model_name_or_path}")
    model = Qwen3VLEmbedder(
        model_name_or_path=args.model_name_or_path,
        # 可选加速与省显存:
        # torch_dtype=torch.bfloat16,
        # attn_implementation="flash_attention_2",
    )
    log_print("")

    # 图像编码：按 batch 调用 process，每个元素 {"image": 本地绝对路径}
    log_print("编码图像...")
    img_embs_list = []
    for i in range(0, len(image_paths), args.image_batch_size):
        batch_paths = image_paths[i : i + args.image_batch_size]
        inputs = [{"image": p} for p in batch_paths]
        emb = model.process(inputs, normalize=True)
        if hasattr(emb, "cpu"):
            emb = emb.cpu().float().numpy()
        else:
            emb = np.array(emb, dtype=np.float32)
        img_embs_list.append(emb)
    img_emb = np.concatenate(img_embs_list, axis=0)
    log_print(f"  图像特征 shape: {img_emb.shape}")

    # 文本编码：按 batch
    log_print("编码文本...")
    txt_embs_list = []
    for i in range(0, len(all_texts), args.text_batch_size):
        batch_texts = all_texts[i : i + args.text_batch_size]
        inputs = [{"text": t} for t in batch_texts]
        emb = model.process(inputs, normalize=True)
        if hasattr(emb, "cpu"):
            emb = emb.cpu().float().numpy()
        else:
            emb = np.array(emb, dtype=np.float32)
        txt_embs_list.append(emb)
    txt_emb = np.concatenate(txt_embs_list, axis=0)
    log_print(f"  文本特征 shape: {txt_emb.shape}")
    log_print("")

    # 相似度与 Recall@10
    sim = img_emb @ txt_emb.T
    r10 = recall_at_k(sim, image_to_gt_indices, k=10)
    log_print(f"Recall@10: {r10:.4f}")

    # 保存结果
    model_name = "Qwen3-VL-Embedding-2B"
    result_file = save_retrieval_results(
        images_info=image_to_textnums,
        all_texts=all_texts,
        all_text_nums=all_text_nums,
        similarity_matrix=sim,
        image_to_gt_indices=image_to_gt_indices,
        model_name=model_name,
        output_dir=run_dir,
        k=10,
    )
    log_print(f"详细结果: {result_file}")

    summary_file = os.path.join(run_dir, "summary.csv")
    save_summary_csv({model_name: {"recall": r10, "result_file": result_file}}, summary_file)
    log_print("=" * 70)
    log_print(f"汇总: {summary_file}")
    log_print(f"日志: {log_file}")


if __name__ == "__main__":
    main()
