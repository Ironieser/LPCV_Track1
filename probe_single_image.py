#!/usr/bin/env python3
"""
单图梯度测试（Probing）：对指定图像与一组 Probing Prompts 计算相似度，
用于分析模型是「没看到物体」还是「对属性/表述敏感」。

示例：2264355654_33ba532cfd_k.jpg（GT: round mouse / black and grey mouse，模型却给 monitor 高分）
"""
import os
import argparse
import torch
import numpy as np
from PIL import Image


# 按你设计的层级 + 对照组 + computer mouse 属性组（排除「mouse」歧义）
PROBING_GROUPS = {
    "A. 原罪组 (Baseline - Failed)": [
        "The round mouse",       # GT
        "The black and grey mouse",  # GT
    ],
    "B. 极简组 (Object Only - Test detection)": [
        "The mouse",
        "A computer mouse",
        "The pointing device",
    ],
    "C. 视觉属性组 (Visual Attributes - Test adjective bias)": [
        "The black mouse",
        "The oval mouse",
        "The small mouse",
        "The plastic mouse",
    ],
    "D. 共现/场景组 (Context - Test association)": [
        "Keyboard and mouse",
        "The mouse next to the keyboard",
        "The mouse on the mousepad",
    ],
    "E. 对照组 (Salience Check - The rivals)": [
        "The monitor",   # 当前 Winner，做分数标杆
        "The computer",
    ],
    "F. computer mouse + 属性 (排除 mouse 歧义，只改表述)": [
        "The round computer mouse",
        "The black and grey computer mouse",
        "The black computer mouse",
        "The grey computer mouse",
        "The oval computer mouse",
        "The small computer mouse",
        "The white computer mouse",
        "The plastic computer mouse",
    ],
}


def parse_args():
    p = argparse.ArgumentParser(description="单图 Probing：图像与 Probing Prompts 的相似度")
    p.add_argument("--image", type=str, default="sample/images/default/2264355654_33ba532cfd_k.jpg",
                   help="图像路径或相对项目根的路径")
    p.add_argument("--model", type=str, default="clip", choices=["clip", "siglip"],
                   help="模型：clip=CLIP-Base-32, siglip=SigLIP-Base")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_image(path):
    if not os.path.isabs(path) and not os.path.isfile(path):
        path = os.path.join(os.path.dirname(__file__) or ".", path)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return Image.open(path).convert("RGB")


def get_all_prompts():
    prompts = []
    group_labels = []
    for group_name, texts in PROBING_GROUPS.items():
        for t in texts:
            prompts.append(t)
            group_labels.append(group_name)
    return prompts, group_labels


def run_clip_probe(model, processor, image_pil, prompts, device):
    model.eval()
    with torch.no_grad():
        img_in = processor(images=image_pil, return_tensors="pt").to(device)
        img_emb = model.get_image_features(**img_in)
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
        txt_in = processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(device)
        txt_emb = model.get_text_features(**txt_in)
        txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
        sim = (img_emb @ txt_emb.T).squeeze(0).cpu().float().numpy()
    return sim


def run_siglip_probe(model, processor, image_pil, prompts, device):
    model.eval()
    max_len = getattr(processor.tokenizer, "model_max_length", 77) or 64
    with torch.no_grad():
        img_in = processor(images=image_pil, return_tensors="pt").to(device)
        img_emb = model.get_image_features(**img_in)
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
        txt_in = processor(text=prompts, return_tensors="pt", padding="max_length", max_length=max_len, truncation=True).to(device)
        txt_emb = model.get_text_features(**txt_in)
        txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
        sim = (img_emb @ txt_emb.T).squeeze(0).cpu().float().numpy()
    return sim


def main():
    args = parse_args()
    image_path = args.image
    image_pil = load_image(image_path)
    prompts, group_labels = get_all_prompts()
    device = args.device

    print("=" * 70)
    print("单图 Probing：梯度测试词 vs 图像相似度")
    print("=" * 70)
    print(f"图像: {os.path.basename(image_path)}")
    print(f"模型: {args.model}")
    print(f"设备: {device}")
    print()

    if args.model == "clip":
        from transformers import CLIPProcessor, CLIPModel
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
        sims = run_clip_probe(model, processor, image_pil, prompts, device)
    else:
        from transformers import AutoProcessor, AutoModel
        processor = AutoProcessor.from_pretrained("google/siglip-base-patch16-224")
        model = AutoModel.from_pretrained("google/siglip-base-patch16-224").to(device)
        sims = run_siglip_probe(model, processor, image_pil, prompts, device)

    # 按组打印
    idx = 0
    for group_name, texts in PROBING_GROUPS.items():
        print(group_name)
        print("-" * 70)
        for t in texts:
            s = float(sims[idx])
            bar = "█" * int(round(s * 50)) + "░" * (50 - int(round(s * 50)))
            print(f"  Sim: {s:.4f}  {bar}  \"{t}\"")
            idx += 1
        print()
    assert idx == len(prompts)

    # 简要解读
    print("=" * 70)
    print("简要解读")
    print("=" * 70)
    idx = 0
    sim_by_prompt = {}
    for group_name, texts in PROBING_GROUPS.items():
        for t in texts:
            sim_by_prompt[t] = float(sims[idx])
            idx += 1
    sim_round = sim_by_prompt.get("The round mouse")
    sim_black_grey = sim_by_prompt.get("The black and grey mouse")
    sim_mouse = sim_by_prompt.get("The mouse")
    sim_monitor = sim_by_prompt.get("The monitor")
    sim_round_cm = sim_by_prompt.get("The round computer mouse")
    sim_black_grey_cm = sim_by_prompt.get("The black and grey computer mouse")
    print(f"  GT 'The round mouse'           Sim = {sim_round:.4f}")
    print(f"  GT 'The black and grey mouse' Sim = {sim_black_grey:.4f}")
    print(f"  极简 'The mouse'              Sim = {sim_mouse:.4f}")
    print(f"  对照组 'The monitor'          Sim = {sim_monitor:.4f}")
    if sim_round_cm is not None:
        print(f"  F组 'The round computer mouse'         Sim = {sim_round_cm:.4f}")
    if sim_black_grey_cm is not None:
        print(f"  F组 'The black and grey computer mouse' Sim = {sim_black_grey_cm:.4f}")
    if sim_mouse is not None and sim_round is not None:
        if sim_mouse > sim_round + 0.02:
            print("  → 若「The mouse」>>「The round mouse」：模型更像「挑食」（认识鼠标，对 round 不敏感）")
        else:
            print("  → 若「The mouse」也不高：模型更像「瞎了」（未突出提取鼠标特征）")
    if sim_round_cm is not None and sim_round is not None:
        print(f"  → mouse vs computer mouse：round 表述 Sim 差 {sim_round_cm - sim_round:+.4f}（正=computer mouse 更高，排除动物歧义后更认）")
    print()


if __name__ == "__main__":
    main()
