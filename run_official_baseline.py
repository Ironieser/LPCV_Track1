#!/usr/bin/env python3
"""
官方 Baseline：与 26LPCVC Track1 Sample Solution 完全一致的推理与评估
- 模型：OpenAI CLIP ViT-B/32 (openai/clip-vit-base-patch32)，与官方 export_onnx 一致
- 图像：224x224；归一化可选 --img_norm：official([0,1]) / standard(mean+std)
- 文本：CLIP tokenizer max_length=77，与官方 text_processing 一致
- 评估：Recall@10（与官方 inference.py 的 evaluate_track1 一致）

官方为何用 [0,1]：样本 solution 为简化上传/ONNX 流程，只做 /255，不做 mean/std，
便于与任意设备/编译管线一致；CLIP 预训练时多用 mean/std，故用 standard 通常更准。
"""
import os
import csv
import argparse
import numpy as np
import torch
from PIL import Image
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity

from retrieval_utils import save_retrieval_results, save_summary_csv


def parse_args():
    p = argparse.ArgumentParser(description="Official LPCVC Track1 baseline (same model & pipeline as sample solution)")
    p.add_argument("--data_dir", type=str, default="sample", help="根目录，下有 Image_to_Textnums CSV、Textnums_to_Texts CSV、images/default/")
    p.add_argument("--img_csv", type=str, default="SampleDataset_Image_to_Textnums 1.csv")
    p.add_argument("--txt_csv", type=str, default="SampleDataset_Textnums_to_Texts 1.csv")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output_dir", type=str, default="runs/official_baseline", help="结果根目录，每次运行会在此下创建 日期_时间 子文件夹")
    p.add_argument("--img_norm", type=str, default="standard", choices=["official", "standard"],
                   help="official: 仅/255 [0,1] 与官方一致; standard: (x/255-mean)/std，CLIP 常规预处理，通常更准")
    return p.parse_args()


def load_csvs(data_dir, img_csv, txt_csv):
    """与 run_retrieval 一致：读 Image->Text_nums 与 Text_num->Text"""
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


def load_images(data_dir, image_names):
    img_dir = os.path.join(data_dir, "images", "default")
    images = []
    for name in image_names:
        path = os.path.join(img_dir, name)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        images.append(Image.open(path).convert("RGB"))
    return images


# --------------- 图像预处理 ---------------
# CLIP 常规预处理：OpenAI 数据集 mean/std（与 HuggingFace CLIPProcessor 默认一致）
CLIP_IMAGE_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
CLIP_IMAGE_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)


def process_image_official(pil_img, target_size=(224, 224)):
    """与官方 utils/img_processing 一致：resize + /255，[0,1]，无 mean/std"""
    img = pil_img.resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))  # (C, H, W)


def process_image_standard(pil_img, target_size=(224, 224)):
    """常规 CLIP 预处理：resize + /255 再 (x - mean) / std"""
    img = pil_img.resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))  # (C, H, W)
    arr = (arr - CLIP_IMAGE_MEAN) / CLIP_IMAGE_STD
    return arr


def tokenize_text_official(prompts, tokenizer, max_length=77):
    """与官方 text_processing / upload_dataset 一致：padding max_length=77"""
    tokens = tokenizer(
        prompts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )["input_ids"]
    return tokens


def run_official_baseline(model, images_nchw, text_ids, device, batch_size=32):
    """
    官方流程：图像 (1,3,224,224) float32 [0,1]，文本 (1,77) int64 -> 归一化后的 embedding
    使用 model.get_image_features / get_text_features 与官方 encoder 行为一致。
    """
    model.eval()
    img_embs, txt_embs = [], []
    with torch.no_grad():
        for i in range(0, len(images_nchw), batch_size):
            batch = torch.from_numpy(np.stack(images_nchw[i : i + batch_size])).float().to(device)
            out = model.get_image_features(pixel_values=batch)
            out = out / out.norm(dim=-1, keepdim=True)
            img_embs.append(out.cpu().float().numpy())
        for i in range(0, len(text_ids), batch_size):
            batch = text_ids[i : i + batch_size].to(device)
            out = model.get_text_features(input_ids=batch)
            out = out / out.norm(dim=-1, keepdim=True)
            txt_embs.append(out.cpu().float().numpy())
    img_embs = np.concatenate(img_embs, axis=0)
    txt_embs = np.concatenate(txt_embs, axis=0)
    return img_embs, txt_embs


def evaluate_track1_official(img_embeds, txt_embeds, image_to_gt_text_ids, txt_id_list, k=10):
    """
    与官方 inference.py evaluate_track1 完全一致：
    - 按行归一化
    - cosine_similarity
    - 每张图 fractional recall: |pred_topk ∩ gt| / |gt|，再取平均
    """
    img_embeds = img_embeds / np.linalg.norm(img_embeds, axis=1, keepdims=True)
    txt_embeds = txt_embeds / np.linalg.norm(txt_embeds, axis=1, keepdims=True)
    sim_matrix = cosine_similarity(img_embeds, txt_embeds)

    recalls = []
    for i in range(len(img_embeds)):
        gt_ids = set(image_to_gt_text_ids[i])
        if len(gt_ids) == 0:
            continue
        top_k_idx = np.argsort(-sim_matrix[i])[:k]
        predicted_txt_ids = set(txt_id_list[idx] for idx in top_k_idx)
        matched = len(gt_ids & predicted_txt_ids)
        recalls.append(matched / len(gt_ids))
    return np.mean(recalls) if recalls else 0.0


def main():
    args = parse_args()
    data_dir = args.data_dir
    device = args.device

    # 本次运行单独目录：runs/official_baseline/YYYYMMDD_HHMMSS/
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(run_dir, exist_ok=True)

    print("=" * 60)
    print("Official LPCVC Track1 Baseline (OpenAI CLIP ViT-B/32)")
    print("=" * 60)
    print(f"数据目录: {data_dir}")
    print(f"设备: {device}")
    print(f"图像归一化: {args.img_norm} (official=[0,1], standard=mean+std)")
    print(f"本次结果目录: {run_dir}")
    print()

    # 1. 加载数据（与 run_retrieval 相同格式）
    image_to_textnums, num_to_text, all_text_nums, all_texts = load_csvs(
        data_dir, args.img_csv, args.txt_csv
    )
    image_names = [x[0] for x in image_to_textnums]
    num_to_idx = {n: i for i, n in enumerate(all_text_nums)}
    image_to_gt_indices = [
        set(num_to_idx[n] for n in nums if n in num_to_idx)
        for _, nums in image_to_textnums
    ]
    # 官方 evaluate 用的是 text_id（即 all_text_nums），不是 index
    image_to_gt_text_ids = [set(nums) for _, nums in image_to_textnums]

    pil_images = load_images(data_dir, image_names)
    n_img, n_txt = len(pil_images), len(all_texts)
    print(f"图像数: {n_img}, 文本数: {n_txt}")

    # 2. 图像预处理（可选官方 [0,1] 或常规 mean/std）
    process_fn = process_image_official if args.img_norm == "official" else process_image_standard
    images_nchw = [process_fn(im) for im in pil_images]
    from transformers import CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_ids = tokenize_text_official(all_texts, tokenizer, max_length=77)

    # 3. 加载与官方一致的模型（OpenAI CLIP ViT-B/32）
    from transformers import CLIPModel

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    model.eval()

    # 4. 推理（文本 max_length=77 与官方一致）
    img_emb, txt_emb = run_official_baseline(model, images_nchw, text_ids, device)

    # 5. 评估（与官方 evaluate_track1 一致）
    recall_official = evaluate_track1_official(
        img_emb, txt_emb, image_to_gt_text_ids, all_text_nums, k=10
    )
    print(f"Recall@10 (official metric): {recall_official:.4f}")

    # 6. 与 run_retrieval 相同的 recall_at_k 计算方式（用 index）做一次校验
    sim = img_emb @ txt_emb.T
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

    recall_index = recall_at_k(sim, image_to_gt_indices, k=10)
    print(f"Recall@10 (index-based, same as run_retrieval): {recall_index:.4f}")

    # 7. 保存详细结果到本次运行目录
    model_label = f"OfficialBaseline-CLIP-ViT-B-32-{args.img_norm}"
    result_file = save_retrieval_results(
        images_info=image_to_textnums,
        all_texts=all_texts,
        all_text_nums=all_text_nums,
        similarity_matrix=sim,
        image_to_gt_indices=image_to_gt_indices,
        model_name=model_label,
        output_dir=run_dir,
        k=10,
    )
    print(f"详细结果: {result_file}")

    summary_file = os.path.join(run_dir, "summary.csv")
    save_summary_csv(
        {model_label: {"recall": recall_official, "result_file": result_file}},
        summary_file,
    )
    print(f"汇总: {summary_file}")
    print("=" * 60)
    print("对比说明：")
    print("  - img_norm=official：与 26LPCVC 官方 sample 一致（图 [0,1]），便于复现官方管线。")
    print("  - img_norm=standard：(x/255-mean)/std，与 HF CLIP 默认一致，通常 Recall 更高。")
    print("  - 与 SigLIP/SigLIP2 的差异来自模型架构与训练数据，可直接用 Recall@10 对比。")
    print("  - 本次结果目录: " + run_dir)
    print("=" * 60)


if __name__ == "__main__":
    main()
