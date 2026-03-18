#!/usr/bin/env python3
"""
使用 DINOv3-CLIP adapter 做 image-text 检索，算 Recall@10。
使用 dinov3clip.adapter.model 模块加载模型。
"""
import os
import csv
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import open_clip
from dinov3clip.adapter.model import Adapter, DinoHF, make_dino_transform
import warnings
warnings.filterwarnings("ignore")


def parse_args():
    p = argparse.ArgumentParser(description="DINOv3-CLIP Image-Text retrieval")
    p.add_argument("--ckpt", type=str,default="dinov3clip/checkpoints/adapter.pt", help="adapter checkpoint 路径")
    p.add_argument("--data_dir", type=str, default="sample", help="数据根目录")
    p.add_argument("--img_csv", type=str, default="SampleDataset_Image_to_Textnums 1.csv")
    p.add_argument("--txt_csv", type=str, default="SampleDataset_Textnums_to_Texts 1.csv")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch_size", type=int, default=32, help="batch size for encoding")
    return p.parse_args()


# Adapter, DinoHF, make_dino_transform 已从 dinov3clip.adapter.model 导入


def load_csvs(data_dir, img_csv, txt_csv):
    """加载图像-文本标注"""
    img_path = os.path.join(data_dir, img_csv)
    txt_path = os.path.join(data_dir, txt_csv)
    
    # Image -> list of text_nums (GT)
    image_to_textnums = []
    with open(img_path, "r", encoding="utf-8-sig") as f:
        r = csv.DictReader(f)
        for row in r:
            name = row["Image_names"].strip()
            nums = [int(x.strip()) for x in row["Text_nums"].strip().split(";")]
            image_to_textnums.append((name, nums))
    
    # text_num -> text string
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
    """加载图像"""
    img_dir = os.path.join(data_dir, "images", "default")
    images = []
    for name in image_names:
        path = os.path.join(img_dir, name)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        images.append(Image.open(path).convert("RGB"))
    return images


def recall_at_k(sim, image_to_gt_text_indices, k=10):
    """
    计算 Recall@k
    sim: (n_images, n_texts) 相似度矩阵
    image_to_gt_text_indices: list of set of int (GT 文本在 all_texts 中的下标)
    """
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


@torch.no_grad()
def main():
    args = parse_args()
    
    # 尝试从 local_config 读取 HF_TOKEN
    try:
        from local_config import HF_TOKEN
        hf_token = HF_TOKEN
    except ImportError:
        hf_token = os.getenv("HF_TOKEN")
    
    if not hf_token:
        print("⚠️  需要 HF_TOKEN 访问 DINOv3 gated 模型")
        print("提示：创建 local_config.py 并设置 HF_TOKEN，或 export HF_TOKEN='your_token'")
        return
    
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # ===== 加载数据集 =====
    print("\n加载数据集...")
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
    print(f"图像数: {len(images_pil)}, 文本数: {len(all_texts)}")
    
    # ===== 加载 checkpoint =====
    print(f"\n加载 checkpoint: {args.ckpt}")
    if not os.path.isfile(args.ckpt):
        print(f"❌ checkpoint 不存在: {args.ckpt}")
        return
    
    ckpt = torch.load(args.ckpt, map_location="cpu")
    
    in_dim = ckpt["in_dim"]
    out_dim = ckpt["clip_dim"]
    dino_id = ckpt["dino_model_id"]
    sz = ckpt.get("dino_force_size", 224)
    clip_name = ckpt["clip_model"]
    clip_pre = ckpt["clip_pretrained"]
    
    # 推断 adapter width
    state = ckpt["adapter"]
    has_wide = ("net.2.weight" in state)
    if has_wide:
        width = state["net.0.weight"].shape[0]
    else:
        width = 0
    
    print(f"  DINOv3: {dino_id}")
    print(f"  CLIP: {clip_name} ({clip_pre})")
    print(f"  Adapter: in_dim={in_dim}, out_dim={out_dim}, width={width}")
    
    # ===== 加载 CLIP 文本编码器 =====
    print("\n加载 CLIP 模型...")
    clip_model, _, _ = open_clip.create_model_and_transforms(
        clip_name, pretrained=clip_pre, device=device
    )
    clip_model.eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer(clip_name)
    
    # ===== 加载 DINOv3 =====
    print("加载 DINOv3 模型...")
    dino = DinoHF(dino_id, hf_token=hf_token, device=device)
    tf = make_dino_transform(sz)
    
    # ===== 加载 Adapter =====
    print("加载 adapter...")
    adapter = Adapter(in_dim, out_dim, width=width).to(device).eval()
    adapter.load_state_dict(state, strict=True)
    
    # ===== 编码图像 (DINOv3 + adapter) =====
    print(f"\n编码图像 (batch_size={args.batch_size})...")
    img_embs = []
    for i in range(0, len(images_pil), args.batch_size):
        batch_img = images_pil[i : i + args.batch_size]
        px = torch.stack([tf(im) for im in batch_img]).to(device)
        # DinoHF.forward() 已经处理了特征提取
        z = dino(px)
        feat = F.normalize(adapter(z), dim=-1)
        img_embs.append(feat.cpu().float().numpy())
        
        if (i // args.batch_size + 1) % 5 == 0 or i + args.batch_size >= len(images_pil):
            print(f"  已处理 {min(i + args.batch_size, len(images_pil))}/{len(images_pil)} 张图像")
    
    img_emb = np.concatenate(img_embs, axis=0)
    
    # ===== 编码文本 (CLIP) =====
    print(f"\n编码文本 (batch_size={args.batch_size})...")
    txt_embs = []
    for i in range(0, len(all_texts), args.batch_size):
        batch_txt = all_texts[i : i + args.batch_size]
        t_tok = tokenizer(batch_txt).to(device)
        feat = F.normalize(clip_model.encode_text(t_tok), dim=-1)
        txt_embs.append(feat.cpu().float().numpy())
        
        if (i // args.batch_size + 1) % 10 == 0 or i + args.batch_size >= len(all_texts):
            print(f"  已处理 {min(i + args.batch_size, len(all_texts))}/{len(all_texts)} 条文本")
    
    txt_emb = np.concatenate(txt_embs, axis=0)
    
    # ===== 计算相似度与 Recall =====
    print("\n计算相似度矩阵...")
    sim = img_emb @ txt_emb.T
    print(f"相似度矩阵形状: {sim.shape}")
    
    print("\n计算 Recall@k...")
    for k in [1, 5, 10]:
        r_k = recall_at_k(sim, image_to_gt_indices, k=k)
        print(f"  Recall@{k}: {r_k:.4f}")
    
    print("\n✅ 完成！")


if __name__ == "__main__":
    main()
