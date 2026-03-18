#!/usr/bin/env python3
"""
基于 CLIP-Base-32 的特征增强 Trick 评测

图像预处理：resize(224,224) + CLIP mean/std，不使用 CLIPProcessor。

Trick A: Flip Consistency
  Feat = (Model(Image) + Model(Flip_H(Image))) / 2

Trick B: Power Normalization
  x' = sign(x) * |x|^α (α=0.5)，再 L2 归一化

分别评测: baseline, +A, +B, +A+B
"""
import os
import csv
import argparse
import numpy as np
import torch
from PIL import Image
from datetime import datetime
import warnings
from retrieval_utils import save_retrieval_results, save_summary_csv

warnings.filterwarnings("ignore")

# CLIP 图像归一化（与 HF OPENAI 一致，resize 224x224 后使用）
CLIP_IMAGE_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
CLIP_IMAGE_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)
CLIP_TARGET_SIZE = (224, 224)


def parse_args():
    p = argparse.ArgumentParser(description="CLIP-Base-32 + Flip/PowerNorm tricks (resize 224x224, no CLIPProcessor)")
    p.add_argument("--data_dir", type=str, default="sample")
    p.add_argument("--img_csv", type=str, default="SampleDataset_Image_to_Textnums 1.csv")
    p.add_argument("--txt_csv", type=str, default="SampleDataset_Textnums_to_Texts 1.csv")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--log_dir", type=str, default="logs")
    p.add_argument("--output_dir", type=str, default="runs/clip_base32_tricks")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--power_alpha", type=float, default=0.5, help="Power norm 指数 α")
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


def load_images(data_dir, image_names):
    img_dir = os.path.join(data_dir, "images", "default")
    images = []
    for name in image_names:
        path = os.path.join(img_dir, name)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        images.append(Image.open(path).convert("RGB"))
    return images


def process_image_resize224(pil_img, target_size=(224, 224)):
    """resize(224,224) + (x/255 - mean)/std，不用 CLIPProcessor。"""
    img = pil_img.resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    arr = (arr - CLIP_IMAGE_MEAN) / CLIP_IMAGE_STD
    return arr


def power_normalize(x, alpha=0.5):
    """x' = sign(x) * |x|^alpha"""
    sign = torch.sign(x)
    abs_x = torch.abs(x).clamp(min=1e-8)
    return sign * torch.pow(abs_x, alpha)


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


def encode_images_with_tricks(model, images_pil, device, batch_size=32,
                              use_flip=False, use_power_norm=False, power_alpha=0.5):
    """CLIP：手动 resize 224x224 + mean/std，再 get_image_features；可选 Flip、PowerNorm。"""
    model.eval()
    img_embs = []
    with torch.no_grad():
        for i in range(0, len(images_pil), batch_size):
            batch_img = images_pil[i : i + batch_size]
            # 不用 CLIPProcessor：resize 224x224 + 归一化
            arrs = [process_image_resize224(im, CLIP_TARGET_SIZE) for im in batch_img]
            tensors = torch.from_numpy(np.stack(arrs)).float().to(device)

            feat = model.get_image_features(pixel_values=tensors)

            if use_flip:
                tensors_flip = torch.flip(tensors, dims=[3])
                feat_flip = model.get_image_features(pixel_values=tensors_flip)
                feat = (feat + feat_flip) / 2.0

            if use_power_norm:
                feat = power_normalize(feat, alpha=power_alpha)

            feat = feat / feat.norm(dim=-1, keepdim=True)
            img_embs.append(feat.cpu().float().numpy())

    return np.concatenate(img_embs, axis=0)


def encode_texts(model, tokenizer, texts, device, batch_size=32, max_length=77):
    """CLIP 文本编码，max_length=77。"""
    model.eval()
    txt_embs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_txt = texts[i : i + batch_size]
            out = tokenizer(
                batch_txt,
                padding="max_length",
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            input_ids = out["input_ids"].to(device)
            feat = model.get_text_features(input_ids=input_ids)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            txt_embs.append(feat.cpu().float().numpy())
    return np.concatenate(txt_embs, axis=0)


def main():
    args = parse_args()
    os.makedirs(args.log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(args.log_dir, f"clip_base32_tricks_{timestamp}.txt")
    run_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(run_dir, exist_ok=True)

    def log_print(msg):
        print(msg)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log_print("=" * 70)
    log_print("CLIP-Base-32 特征增强 Trick 评测 (resize 224×224, 无 CLIPProcessor)")
    log_print("=" * 70)
    log_print(f"数据目录: {args.data_dir}")
    log_print(f"设备: {args.device}  batch_size: {args.batch_size}  power_alpha: {args.power_alpha}")
    log_print(f"结果目录: {run_dir}")
    log_print("")

    try:
        from transformers import CLIPModel, CLIPTokenizer
    except ImportError:
        log_print("❌ 请安装: pip install transformers")
        return

    model_id = "openai/clip-vit-base-patch32"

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
    images_pil = load_images(args.data_dir, image_names)
    log_print(f"图像数: {len(images_pil)}, 文本数: {len(all_texts)}")
    log_print("")

    # 只加载 CLIP 模型和 tokenizer（不用 CLIPProcessor）
    log_print(f"加载 CLIP-Base-32: {model_id} (仅 CLIPModel + CLIPTokenizer)")
    tokenizer = CLIPTokenizer.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(args.device)
    log_print("  图像预处理: resize(224,224) + CLIP mean/std")
    log_print("")

    # 文本特征只算一次
    log_print("编码文本...")
    txt_emb = encode_texts(model, tokenizer, all_texts, args.device, args.batch_size)
    log_print("")

    # 四种配置
    configs = [
        ("CLIP-Base-32 (baseline)", False, False),
        ("CLIP-Base-32 + Flip (A)", True, False),
        ("CLIP-Base-32 + PowerNorm (B)", False, True),
        ("CLIP-Base-32 + Flip + PowerNorm (A+B)", True, True),
    ]
    all_model_results = {}

    for name, use_flip, use_power in configs:
        log_print("-" * 70)
        log_print(f"配置: {name}")
        log_print(f"  Flip={use_flip}, PowerNorm(α={args.power_alpha})={use_power}")
        img_emb = encode_images_with_tricks(
            model, images_pil, args.device, args.batch_size,
            use_flip=use_flip, use_power_norm=use_power, power_alpha=args.power_alpha,
        )
        sim = img_emb @ txt_emb.T
        r10 = recall_at_k(sim, image_to_gt_indices, k=10)
        safe_name = name.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_").replace("+", "_")
        result_file = save_retrieval_results(
            images_info=image_to_textnums,
            all_texts=all_texts,
            all_text_nums=all_text_nums,
            similarity_matrix=sim,
            image_to_gt_indices=image_to_gt_indices,
            model_name=safe_name,
            output_dir=run_dir,
            k=10,
        )
        all_model_results[name] = {"recall": r10, "result_file": result_file}
        log_print(f"  Recall@10: {r10:.4f}")
        log_print(f"  结果: {result_file}")
        log_print("")

    # 汇总
    log_print("=" * 70)
    log_print("汇总")
    log_print("=" * 70)
    log_print(f"{'配置':<45} {'Recall@10':>10}")
    log_print("-" * 70)
    for name, _, _ in configs:
        r = all_model_results[name]["recall"]
        log_print(f"{name:<45} {r:>10.4f}")
    log_print("=" * 70)

    summary_file = os.path.join(run_dir, "summary.csv")
    save_summary_csv(all_model_results, summary_file)
    log_print(f"汇总已保存: {summary_file}")
    log_print(f"日志: {log_file}")


if __name__ == "__main__":
    main()
