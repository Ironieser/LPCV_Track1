#!/usr/bin/env python3
"""
使用 NVIDIA C-RADIOv4 系列 + SigLIP2 适配器，在 LPCVC Track1 示例检索数据集上做图文检索评测。

特点：
- 图像 encoder：C-RADIOv4-H 或 C-RADIOv4-SO400M（通过 TorchHub 加载）
- 文本 encoder：RADIO 的 SigLIP2 适配器（adaptor_names=['siglip2-g']）
- 数据与评估逻辑：沿用 sample solution / run_mobileclip_retrieval.py（Image_to_Textnums / Textnums_to_Texts + Recall@10）

使用示例（在仓库根目录）：
    python run_radio_zeroshot_retrieval.py \
        --data_dir sample \
        --model_version c-radio_v4-h \
        --device cuda

依赖：
    pip install torch torchvision transformers
    # 第一次使用 TorchHub 时会自动从 NVlabs/RADIO 拉代码与权重
"""
import os
import csv
import argparse
from datetime import datetime

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

from retrieval_utils import save_retrieval_results, save_summary_csv


def parse_args():
    p = argparse.ArgumentParser(description="C-RADIOv4 + SigLIP2 图文检索评测")
    p.add_argument("--data_dir", type=str, default="sample")
    p.add_argument("--img_csv", type=str, default="SampleDataset_Image_to_Textnums.csv")
    p.add_argument("--txt_csv", type=str, default="SampleDataset_Textnums_to_Texts.csv")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--log_dir", type=str, default="logs")
    p.add_argument("--output_dir", type=str, default="runs/radio", help="结果根目录，每次运行会在此下创建 日期_时间 子文件夹")
    p.add_argument("--batch_size", type=int, default=8, help="仅用于文本编码；图像按张处理以适配 RADIO 的动态分辨率")
    p.add_argument(
        "--model_version",
        type=str,
        default="c-radio_v4-h",
        help="RADIO 模型版本：c-radio_v4-h 或 c-radio_v4-so400m 等",
    )
    return p.parse_args()


def load_csvs(data_dir, img_csv, txt_csv):
    """与 run_mobileclip_retrieval.py 相同的 CSV 读取逻辑。"""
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
    """与 run_mobileclip_retrieval.py 相同的图像路径约定：data_dir/images/default/"""
    img_dir = os.path.join(data_dir, "images", "default")
    images = []
    for name in image_names:
        path = os.path.join(img_dir, name)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        images.append(Image.open(path).convert("RGB"))
    return images


def recall_at_k(sim, image_to_gt_text_indices, k=10):
    """与 run_mobileclip_retrieval.py 中相同的 Recall@k 实现。"""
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


def encode_texts_siglip_adaptor(adaptor, texts, device, batch_size=8):
    """使用 RADIO SigLIP2 适配器对文本做编码，返回 [N_txt, D] numpy 数组（已 L2 归一化）。"""
    feats = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        with torch.no_grad():
            # SigLIP2WrappedTokenizer 返回 transformers 的 BatchEncoding，
            # 其本身支持 .to(device) 将内部张量移动到指定设备。
            tok = adaptor.tokenizer(batch).to(device)
            emb = adaptor.encode_text(tok, normalize=True)  # [B, D]，已归一化
        feats.append(emb.cpu().float().numpy())
    return np.concatenate(feats, axis=0)


def encode_images_radio_siglip(model, images_pil, device):
    """逐张图像用 RADIO + SigLIP2 adaptor 编码，返回 [N_img, D] numpy 数组（L2 归一化）。"""
    from torchvision.transforms.functional import pil_to_tensor

    img_embs = []
    model = model.to(device).eval()

    with torch.no_grad():
        for img in images_pil:
            x = pil_to_tensor(img).to(dtype=torch.float32, device=device)
            x.div_(255.0)
            x = x.unsqueeze(0)  # [1, 3, H, W]

            # RADIO 要求分辨率为 16 的倍数，使用官方 helper 对齐
            nearest_res = model.get_nearest_supported_resolution(*x.shape[-2:])
            x = F.interpolate(x, nearest_res, mode="bilinear", align_corners=False)

            # 仅取 SigLIP2 adaptor 的 summary 向量
            # 根据官方 README，启用 adaptor 时 forward 直接返回一个 dict：
            #   {"backbone": (summary, features), "siglip2-g": (summary, features), ...}
            vis_out = model(x)
            sig2_vis_summary, _ = vis_out["siglip2-g"]  # [1, D]
            sig2_vis_summary = F.normalize(sig2_vis_summary, dim=-1)
            img_embs.append(sig2_vis_summary.cpu().float().numpy())

    return np.concatenate(img_embs, axis=0)


def main():
    args = parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(args.log_dir, f"radio_results_{timestamp}.txt")
    run_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(run_dir, exist_ok=True)

    def log_print(msg: str):
        print(msg)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    log_print("=" * 80)
    log_print(f"C-RADIOv4 + SigLIP2 图文检索评测 - {timestamp}")
    log_print("=" * 80)
    log_print(f"数据目录: {args.data_dir}")
    log_print(f"设备: {args.device}")
    log_print(f"Batch size (text): {args.batch_size}")
    log_print(f"RADIO 版本: {args.model_version}")
    log_print(f"日志文件: {log_file}")
    log_print(f"本次结果目录: {run_dir}")
    log_print("")

    # 检查 TorchHub / GPU
    if not torch.cuda.is_available() and "cuda" in args.device:
        log_print("⚠️  当前没有可用 CUDA，建议将 --device 改为 cpu 或启用 GPU。")

    # 加载数据集（与 MobileCLIP baseline 完全一致）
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

    # 加载 RADIO 模型 + SigLIP2 适配器
    log_print("加载 C-RADIOv4 模型（TorchHub: NVlabs/RADIO）...")
    try:
        model = torch.hub.load(
            "NVlabs/RADIO",
            "radio_model",
            version=args.model_version,
            progress=True,
            skip_validation=True,
            adaptor_names=["siglip2-g"],
            force_reload=False,
        )
        model = model.to(args.device).eval()
        log_print("✅ RADIO 模型加载成功")
    except Exception as e:
        log_print(f"❌ RADIO 模型加载失败: {str(e)[:200]}")
        return

    if "siglip2-g" not in model.adaptors:
        log_print("❌ 找不到 'siglip2-g' 适配器，无法进行图文对齐。")
        return

    sig2_adaptor = model.adaptors["siglip2-g"]
    log_print("✅ SigLIP2 适配器已加载")
    log_print("")

    device = torch.device(args.device)

    # 编码文本
    log_print("编码文本（SigLIP2 text encoder）...")
    txt_emb = encode_texts_siglip_adaptor(sig2_adaptor, all_texts, device=device, batch_size=args.batch_size)
    log_print(f"文本嵌入形状: {txt_emb.shape}")

    # 编码图像
    log_print("编码图像（RADIO + SigLIP2 visual adaptor）...")
    img_emb = encode_images_radio_siglip(model, images_pil, device=device)
    log_print(f"图像嵌入形状: {img_emb.shape}")

    # 计算相似度与 Recall@10
    log_print("计算相似度矩阵与 Recall@10 ...")
    sim = img_emb @ txt_emb.T
    r10 = recall_at_k(sim, image_to_gt_indices, k=10)
    log_print(f"✅ Recall@10: {r10:.4f}")

    # 保存详细检索结果
    result_file = save_retrieval_results(
        images_info=image_to_textnums,
        all_texts=all_texts,
        all_text_nums=all_text_nums,
        similarity_matrix=sim,
        image_to_gt_indices=image_to_gt_indices,
        model_name=args.model_version,
        output_dir=run_dir,
        k=10,
    )
    log_print(f"详细结果: {result_file}")

    # 汇总 CSV
    summary = {
        args.model_version: {
            "recall": r10,
            "result_file": result_file,
        }
    }
    summary_file = os.path.join(run_dir, "summary.csv")
    save_summary_csv(summary, summary_file)

    log_print("=" * 80)
    log_print(f"汇总: {summary_file}")
    log_print("=" * 80)


if __name__ == "__main__":
    main()

