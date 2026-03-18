#!/usr/bin/env python3
"""
仅用 LPCV Layer Imitation 训练得到的 MobileCLIP-S1 权重，在 sample 上做图像-文本检索评测。
用法: python run_custom_s1_retrieval.py --checkpoint LPCV2025_Track1_Winning_Solution/output/40_469.pt
"""
import os
import sys
import csv
import copy
import argparse
import numpy as np
import torch
from PIL import Image
from datetime import datetime
import warnings
from retrieval_utils import save_retrieval_results, save_summary_csv
warnings.filterwarnings("ignore")


def parse_args():
    p = argparse.ArgumentParser(description="仅跑自定义 MobileCLIP-S1 (LPCV Layer Imitation) 检索")
    p.add_argument("--checkpoint", type=str, required=True,
                   help="LPCV 训练得到的权重路径，如 LPCV2025_Track1_Winning_Solution/output/40_469.pt")
    p.add_argument("--lpcv_root", type=str, default=None,
                   help="LPCV 方案根目录，默认由 checkpoint 路径推断 (上级的上级若为 output)")
    p.add_argument("--data_dir", type=str, default="sample")
    p.add_argument("--img_csv", type=str, default="SampleDataset_Image_to_Textnums.csv")
    p.add_argument("--txt_csv", type=str, default="SampleDataset_Textnums_to_Texts.csv")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output_dir", type=str, default="runs/custom_s1")
    p.add_argument("--batch_size", type=int, default=32)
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


def load_model_and_encode(ckpt_path, lpcv_root, images_pil, all_texts, device, batch_size):
    """加载 LPCV 压缩 S1，返回 (img_emb, txt_emb) 或 (None, None)。"""
    if lpcv_root not in sys.path:
        sys.path.insert(0, lpcv_root)
    try:
        import mobileclip
        from train import compress_model, GROUP1, GROUP2
    except Exception as e:
        raise RuntimeError(f"无法导入 LPCV mobileclip/train: {e}") from e

    pretrained_path = os.path.join(lpcv_root, "weight", "mobileclip_s1.pt")
    if not os.path.isfile(pretrained_path):
        raise FileNotFoundError(f"未找到 LPCV 预训练权重: {pretrained_path}")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"未找到 checkpoint: {ckpt_path}")

    full_model, _, preprocess = mobileclip.create_model_and_transforms(
        "mobileclip_s1", pretrained=pretrained_path, reparameterize=False
    )
    img_encoder = full_model.image_encoder.model
    compressed = compress_model(copy.deepcopy(img_encoder), 4, GROUP1, GROUP2)
    ckpt = torch.load(ckpt_path, weights_only=True, map_location="cpu")
    compressed.load_state_dict(ckpt["state_dict"], strict=True)
    full_model.image_encoder.model = compressed
    full_model = full_model.to(device)
    full_model.eval()
    tokenizer = mobileclip.get_tokenizer("mobileclip_s1")

    img_embs = []
    with torch.no_grad():
        for i in range(0, len(images_pil), batch_size):
            batch = images_pil[i : i + batch_size]
            tensors = torch.stack([preprocess(im) for im in batch]).to(device)
            feats = full_model.encode_image(tensors, normalize=True)
            img_embs.append(feats.cpu().float().numpy())
    img_emb = np.concatenate(img_embs, axis=0)

    txt_list = []
    with torch.no_grad():
        for i in range(0, len(all_texts), batch_size):
            batch_txt = all_texts[i : i + batch_size]
            toks = torch.stack([tokenizer(t) for t in batch_txt]).to(device)
            # text_encoder 期望 [batch_size, context_length]；tokenizer 单句可能返回 (1, L)，stack 后为 (B,1,L)，需 squeeze
            if toks.dim() == 3 and toks.size(1) == 1:
                toks = toks.squeeze(1)
            feats = full_model.encode_text(toks, normalize=True)
            txt_list.append(feats.cpu().float().numpy())
    txt_emb = np.concatenate(txt_list, axis=0)
    return img_emb, txt_emb


def main():
    args = parse_args()
    ckpt_abs = os.path.abspath(args.checkpoint)
    lpcv_root = args.lpcv_root
    if lpcv_root is None:
        parent = os.path.dirname(ckpt_abs)
        lpcv_root = os.path.dirname(parent) if os.path.basename(parent) == "output" else parent
    lpcv_root = os.path.abspath(lpcv_root)

    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(run_dir, exist_ok=True)
    log_file = os.path.join(run_dir, "log.txt")

    def log_print(msg):
        print(msg)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log_print("=" * 60)
    log_print("自定义 MobileCLIP-S1 (LPCV Layer Imitation) 检索")
    log_print("=" * 60)
    log_print(f"Checkpoint: {args.checkpoint}")
    log_print(f"LPCV 根目录: {lpcv_root}")
    log_print(f"数据目录: {args.data_dir}")
    log_print(f"设备: {args.device}  batch_size: {args.batch_size}")
    log_print(f"结果目录: {run_dir}")
    log_print("")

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

    log_print("加载模型并编码...")
    try:
        img_emb, txt_emb = load_model_and_encode(
            ckpt_abs, lpcv_root, images_pil, all_texts,
            args.device, args.batch_size
        )
    except Exception as e:
        log_print(f"❌ 失败: {e}")
        import traceback
        log_print(traceback.format_exc())
        return

    sim = img_emb @ txt_emb.T
    r10 = recall_at_k(sim, image_to_gt_indices, k=10)
    model_name = "MobileCLIP-S1-LayerImitation"

    result_file = save_retrieval_results(
        images_info=image_to_textnums,
        all_texts=all_texts,
        all_text_nums=all_text_nums,
        similarity_matrix=sim,
        image_to_gt_indices=image_to_gt_indices,
        model_name=model_name,
        output_dir=run_dir,
        k=10
    )
    all_model_results = {model_name: {"recall": r10, "result_file": result_file}}
    save_summary_csv(all_model_results, os.path.join(run_dir, "summary.csv"))

    log_print(f"Recall@10: {r10:.4f}")
    log_print(f"详细结果: {result_file}")
    log_print("=" * 60)


if __name__ == "__main__":
    main()
