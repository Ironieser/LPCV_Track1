#!/usr/bin/env python3
"""
测速脚本：CLIP ViT-B/32 与 MobileCLIP-S1
- 图像编码速度（images/s、ms/image）
- 文本编码速度（texts/s、ms/text）
- 可选 warmup 与多次取平均
"""
import os
import sys
import argparse
import numpy as np
import torch
from PIL import Image
import time
import warnings

warnings.filterwarnings("ignore")

# 项目根目录
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# CLIP 图像预处理（与 run_retrieval align 一致）
CLIP_IMAGE_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
CLIP_IMAGE_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)


def _process_image_clip_align(pil_img, target_size=(224, 224)):
    """resize(224,224) + (x/255-mean)/std"""
    img = pil_img.resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    arr = (arr - CLIP_IMAGE_MEAN) / CLIP_IMAGE_STD
    return arr


def load_sample_data(data_dir, img_csv, txt_csv, max_images=None, max_texts=None):
    """加载 sample 下的图像和文本列表。"""
    import csv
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

    image_names = [x[0] for x in image_to_textnums]
    if max_images:
        image_names = image_names[:max_images]
    img_dir = os.path.join(data_dir, "images", "default")
    images_pil = []
    for name in image_names:
        path = os.path.join(img_dir, name)
        if not os.path.isfile(path):
            continue
        images_pil.append(Image.open(path).convert("RGB"))

    if max_texts:
        all_texts = all_texts[:max_texts]
    return images_pil, all_texts


def benchmark_clip_b32(images_pil, texts, device, batch_size=32, num_warmup=2, num_runs=10):
    """测速 CLIP ViT-B/32（HuggingFace）。避免 CLIPProcessor 以绕过 mistral_common 依赖冲突。"""
    from transformers import CLIPModel, CLIPTokenizer

    model_id = "openai/clip-vit-base-patch32"
    print(f"  加载 CLIP ViT-B/32: {model_id} ...")
    # 分别加载 image_processor 和 tokenizer，避免 CLIPProcessor 触发 mistral_common 导入错误
    tokenizer = CLIPTokenizer.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(device)
    model.eval()

    n_img, n_txt = len(images_pil), len(texts)
    # 预处理图像（align：resize 224x224 + mean/std）
    images_nchw = [_process_image_clip_align(im) for im in images_pil]
    text_ids = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=77,
        return_tensors="pt",
    )["input_ids"]

    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            for i in range(0, len(images_nchw), batch_size):
                batch = torch.from_numpy(np.stack(images_nchw[i : i + batch_size])).float().to(device)
                _ = model.get_image_features(pixel_values=batch)
            for i in range(0, len(text_ids), batch_size):
                batch = text_ids[i : i + batch_size].to(device)
                _ = model.get_text_features(input_ids=batch)
    if device == "cuda":
        torch.cuda.synchronize()

    # 图像编码测速
    img_times = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(0, len(images_nchw), batch_size):
                batch = torch.from_numpy(np.stack(images_nchw[i : i + batch_size])).float().to(device)
                out = model.get_image_features(pixel_values=batch)
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            img_times.append((t1 - t0) * 1000)  # ms

    # 文本编码测速
    txt_times = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(0, len(text_ids), batch_size):
                batch = text_ids[i : i + batch_size].to(device)
                out = model.get_text_features(input_ids=batch)
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            txt_times.append((t1 - t0) * 1000)  # ms

    del model, tokenizer
    if device == "cuda":
        torch.cuda.empty_cache()

    img_ms_mean = np.mean(img_times)
    img_ms_std = np.std(img_times)
    txt_ms_mean = np.mean(txt_times)
    txt_ms_std = np.std(txt_times)

    return {
        "name": "CLIP ViT-B/32",
        "n_images": n_img,
        "n_texts": n_txt,
        "batch_size": batch_size,
        "img_total_ms_mean": img_ms_mean,
        "img_total_ms_std": img_ms_std,
        "txt_total_ms_mean": txt_ms_mean,
        "txt_total_ms_std": txt_ms_std,
        "img_per_sec": n_img / (img_ms_mean / 1000),
        "txt_per_sec": n_txt / (txt_ms_mean / 1000),
        "ms_per_image": img_ms_mean / n_img,
        "ms_per_text": txt_ms_mean / n_txt,
    }


def benchmark_mobileclip_s1(images_pil, texts, device, batch_size=32, num_warmup=2, num_runs=10):
    """测速 MobileCLIP-S1（open_clip）。"""
    import open_clip

    model_name = "MobileCLIP-S1"
    pretrained = "datacompdr"
    print(f"  加载 MobileCLIP-S1 ({pretrained}) ...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrained,
        image_mean=(0, 0, 0),
        image_std=(1, 1, 1),
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    model = model.to(device)
    model.eval()

    # 尝试 reparameterize 加速
    try:
        from mobileclip.modules.common.mobileone import reparameterize_model
        model = reparameterize_model(model)
        print("  使用 reparameterize 优化")
    except Exception:
        pass

    n_img, n_txt = len(images_pil), len(texts)

    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            for i in range(0, len(images_pil), batch_size):
                batch = images_pil[i : i + batch_size]
                tensors = torch.stack([preprocess(im) for im in batch]).to(device)
                _ = model.encode_image(tensors)
            for i in range(0, len(texts), batch_size):
                batch_txt = texts[i : i + batch_size]
                toks = tokenizer(batch_txt).to(device)
                _ = model.encode_text(toks)
    if device == "cuda":
        torch.cuda.synchronize()

    # 图像编码测速
    img_times = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(0, len(images_pil), batch_size):
                batch = images_pil[i : i + batch_size]
                tensors = torch.stack([preprocess(im) for im in batch]).to(device)
                _ = model.encode_image(tensors)
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            img_times.append((t1 - t0) * 1000)  # ms

    # 文本编码测速
    txt_times = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(0, len(texts), batch_size):
                batch_txt = texts[i : i + batch_size]
                toks = tokenizer(batch_txt).to(device)
                _ = model.encode_text(toks)
            if device == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            txt_times.append((t1 - t0) * 1000)  # ms

    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    img_ms_mean = np.mean(img_times)
    img_ms_std = np.std(img_times)
    txt_ms_mean = np.mean(txt_times)
    txt_ms_std = np.std(txt_times)

    return {
        "name": "MobileCLIP-S1",
        "n_images": n_img,
        "n_texts": n_txt,
        "batch_size": batch_size,
        "img_total_ms_mean": img_ms_mean,
        "img_total_ms_std": img_ms_std,
        "txt_total_ms_mean": txt_ms_mean,
        "txt_total_ms_std": txt_ms_std,
        "img_per_sec": n_img / (img_ms_mean / 1000),
        "txt_per_sec": n_txt / (txt_ms_mean / 1000),
        "ms_per_image": img_ms_mean / n_img,
        "ms_per_text": txt_ms_mean / n_txt,
    }


def print_results(stats):
    print(f"\n  [{stats['name']}]")
    print(f"    图像: {stats['n_images']} 张, batch={stats['batch_size']}")
    print(f"      总耗时: {stats['img_total_ms_mean']:.1f} ± {stats['img_total_ms_std']:.1f} ms")
    print(f"      吞吐:   {stats['img_per_sec']:.1f} images/s")
    print(f"      单张:   {stats['ms_per_image']:.2f} ms/image")
    print(f"    文本: {stats['n_texts']} 条, batch={stats['batch_size']}")
    print(f"      总耗时: {stats['txt_total_ms_mean']:.1f} ± {stats['txt_total_ms_std']:.1f} ms")
    print(f"      吞吐:   {stats['txt_per_sec']:.1f} texts/s")
    print(f"      单条:   {stats['ms_per_text']:.2f} ms/text")


def main():
    p = argparse.ArgumentParser(description="CLIP B/32 与 MobileCLIP-S1 测速")
    p.add_argument("--data_dir", type=str, default="sample")
    p.add_argument("--img_csv", type=str, default="SampleDataset_Image_to_Textnums 1.csv")
    p.add_argument("--txt_csv", type=str, default="SampleDataset_Textnums_to_Texts 1.csv")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_warmup", type=int, default=2)
    p.add_argument("--num_runs", type=int, default=10)
    p.add_argument("--max_images", type=int, default=None, help="最多用多少张图测速，默认全部")
    p.add_argument("--max_texts", type=int, default=None, help="最多用多少条文本测速，默认全部")
    p.add_argument("--clip_only", action="store_true", help="只测 CLIP B/32")
    p.add_argument("--mobileclip_only", action="store_true", help="只测 MobileCLIP-S1")
    args = p.parse_args()

    print("=" * 60)
    print("CLIP ViT-B/32 vs MobileCLIP-S1 测速")
    print("=" * 60)
    print(f"设备: {args.device}")
    print(f"batch_size={args.batch_size}, warmup={args.num_warmup}, runs={args.num_runs}")
    print("")

    images_pil, texts = load_sample_data(
        args.data_dir, args.img_csv, args.txt_csv,
        max_images=args.max_images, max_texts=args.max_texts
    )
    print(f"数据: {len(images_pil)} 张图像, {len(texts)} 条文本")
    if len(images_pil) == 0 or len(texts) == 0:
        print("错误: 未加载到图像或文本，请检查 data_dir 与 CSV")
        return

    results = []

    if not args.mobileclip_only:
        print("\n--- CLIP ViT-B/32 ---")
        try:
            stats = benchmark_clip_b32(
                images_pil, texts, args.device,
                batch_size=args.batch_size,
                num_warmup=args.num_warmup,
                num_runs=args.num_runs,
            )
            results.append(stats)
            print_results(stats)
        except Exception as e:
            print(f"  CLIP 测速失败: {e}")
            import traceback
            traceback.print_exc()

    if not args.clip_only:
        print("\n--- MobileCLIP-S1 ---")
        try:
            stats = benchmark_mobileclip_s1(
                images_pil, texts, args.device,
                batch_size=args.batch_size,
                num_warmup=args.num_warmup,
                num_runs=args.num_runs,
            )
            results.append(stats)
            print_results(stats)
        except Exception as e:
            print(f"  MobileCLIP 测速失败: {e}")
            import traceback
            traceback.print_exc()

    # 汇总对比
    if len(results) >= 2:
        print("\n" + "=" * 60)
        print("汇总对比")
        print("=" * 60)
        print(f"{'模型':<20} {'images/s':>10} {'ms/image':>12} {'texts/s':>10} {'ms/text':>10}")
        print("-" * 60)
        for s in results:
            print(f"{s['name']:<20} {s['img_per_sec']:>10.1f} {s['ms_per_image']:>10.2f}   {s['txt_per_sec']:>10.1f} {s['ms_per_text']:>10.2f}")
    print("")


if __name__ == "__main__":
    main()
