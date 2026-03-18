#!/usr/bin/env python3
"""
单独评测 MobileCLIP2-S4：与 export_onnx_mobileclip2_s4 对齐的预处理与 PadFix，验证能否跑通并得到 Recall@10。

- 图像：224×224，[0,1] 后做 OPENAI mean/std 归一化（与 S4 wrapper 一致）
- 文本：CLIP tokenizer (openai/clip-vit-base-patch32) + MinimalPadFix，与导出一致

用法：
  python test_mobileclip2_pipeline_align.py
  python test_mobileclip2_pipeline_align.py --data_dir /path/to/sample
"""
import os
import sys
import csv
import argparse
import numpy as np
import torch
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# 与 export_onnx_mobileclip2_s4 一致
MODEL_NAME = "MobileCLIP2-S4"
PRETRAINED = "dfndr2b"
IMAGE_SIZE = 224
CONTEXT_LENGTH = 77
OPENAI_MEAN = np.array((0.48145466, 0.4578275, 0.40821073), dtype=np.float32).reshape(1, 3, 1, 1)
OPENAI_STD = np.array((0.26862954, 0.26130258, 0.27577711), dtype=np.float32).reshape(1, 3, 1, 1)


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


def preprocess_image_224_openai_norm(pil_img, target_size=(224, 224)):
    """224×224，[0,1] 再 OPENAI mean/std 归一化，与 export_onnx_mobileclip2_s4 的 image wrapper 一致。"""
    img = pil_img.resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    # (3,H,W) -> (1,3,1,1) broadcast 减 mean 除 std
    chw = chw[np.newaxis, ...]
    chw = (chw - OPENAI_MEAN) / OPENAI_STD
    return chw[0]


def tokenize_clip_transformers(prompts, device="cpu"):
    from transformers import CLIPTokenizer
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    toks = tokenizer(
        prompts,
        padding="max_length",
        truncation=True,
        max_length=77,
        return_tensors="pt",
    )["input_ids"].to(torch.int64).to(device)
    return toks


def pad_fix_clip_ids_minimal(clip_ids_np, context_length=77):
    """与 export_onnx_mobileclip2_s4 的 MinimalPadFix 一致。"""
    ids = np.asarray(clip_ids_np, dtype=np.int32)
    pos = np.arange(context_length, dtype=np.int32).reshape(1, -1)
    eos_index = np.argmax(ids, axis=1, keepdims=True)
    mask = (pos <= eos_index).astype(np.int32)
    fixed = ids * mask
    return fixed.astype(np.int64)


def run_test_mobileclip2_s4(data_dir, img_csv, txt_csv, device="cuda", batch_size=32):
    import open_clip

    image_to_textnums, num_to_text, all_text_nums, all_texts = load_csvs(data_dir, img_csv, txt_csv)
    image_names = [x[0] for x in image_to_textnums]
    num_to_idx = {n: i for i, n in enumerate(all_text_nums)}
    image_to_gt_indices = [
        set(num_to_idx[n] for n in nums if n in num_to_idx)
        for _, nums in image_to_textnums
    ]
    images_pil = load_images(data_dir, image_names)

    print(f"加载 {MODEL_NAME} ...")
    model, _, _ = open_clip.create_model_and_transforms(
        MODEL_NAME,
        pretrained=PRETRAINED,
        force_image_size=IMAGE_SIZE,
    )
    model = model.to(device)
    model.eval()

    img_tensors = []
    for pil in images_pil:
        arr = preprocess_image_224_openai_norm(pil, target_size=(IMAGE_SIZE, IMAGE_SIZE))
        img_tensors.append(arr)
    img_batch = torch.from_numpy(np.stack(img_tensors)).float().to(device)

    clip_ids = tokenize_clip_transformers(all_texts, device="cpu").numpy()
    fixed_ids = pad_fix_clip_ids_minimal(clip_ids)
    text_tokens = torch.from_numpy(fixed_ids).long().to(device)

    with torch.no_grad():
        img_emb = model.encode_image(img_batch)
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
        txt_emb = []
        for i in range(0, text_tokens.shape[0], batch_size):
            batch = text_tokens[i : i + batch_size]
            out = model.encode_text(batch)
            out = out / out.norm(dim=-1, keepdim=True)
            txt_emb.append(out.cpu().numpy())
        txt_emb = np.concatenate(txt_emb, axis=0)
    img_emb = img_emb.cpu().numpy()

    sim = img_emb @ txt_emb.T
    r10 = recall_at_k(sim, image_to_gt_indices, k=10)
    return r10


def main():
    default_data_dir = os.path.join(REPO_ROOT, "sample")
    p = argparse.ArgumentParser(description="MobileCLIP2-S4 评测（与 export_onnx_mobileclip2_s4 对齐）")
    p.add_argument("--data_dir", type=str, default=default_data_dir,
                    help=f"含 CSV 与 images/default/ 的目录")
    p.add_argument("--img_csv", type=str, default="SampleDataset_Image_to_Textnums.csv")
    p.add_argument("--txt_csv", type=str, default="SampleDataset_Textnums_to_Texts.csv")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    data_dir = args.data_dir
    img_csv_path = os.path.join(data_dir, args.img_csv)
    if not os.path.isfile(img_csv_path):
        print(f"错误: 未找到 {img_csv_path}")
        print(f"  默认 data_dir: {default_data_dir}")
        sys.exit(1)

    print("=" * 60)
    print("MobileCLIP2-S4 评测（224 + OPENAI norm + CLIP token + MinimalPadFix）")
    print("=" * 60)
    print(f"数据: {data_dir}")
    print(f"设备: {args.device}")
    try:
        r10 = run_test_mobileclip2_s4(
            data_dir, args.img_csv, args.txt_csv,
            device=args.device,
        )
        print(f"\nRecall@10 = {r10:.4f}")
        print("跑通 ✓")
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
