#!/usr/bin/env python3
"""
飞机图单图 Probing：以 60285493_978c49f335_o.jpg 为例，
测试 plane 颜色（white, grey, black 等）、同义词（plane / airplane / aircraft 等），
并与当前 top10 最低分 red bus 0.2213 对比。Base 为 "The plane"。
"""
import os
import argparse
import torch
import numpy as np
from PIL import Image

# 图像默认路径（与 errors 中 09_60285493_978c49f335_o.jpg 对应原图）
DEFAULT_IMAGE = "sample/images/default/60285493_978c49f335_o.jpg"

# 参考：该图 top10 最低为 red bus 0.2213
PROBING_GROUPS = {
    "A. Base": [
        "The plane",
    ],
    "B. 同义词 (Synonyms)": [
        "The airplane",
        "The aircraft",
        "The jet",
        "The aeroplane",
        "A plane",
        "An airplane",
        "A jet",
        "An aircraft",
    ],
    "C. 颜色 - plane": [
        "The white plane",
        "The grey plane",
        "The gray plane",
        "The black plane",
        "The red plane",
        "The blue plane",
        "The silver plane",
        "The yellow plane",
        "The light grey plane",
        "The dark grey plane",
    ],
    "D. 颜色 - airplane": [
        "The white airplane",
        "The grey airplane",
        "The gray airplane",
        "The black airplane",
        "The red airplane",
        "The blue airplane",
        "The silver airplane",
        "The yellow airplane",
        "The light grey airplane",
        "The dark grey airplane",
    ],
    "D2. 颜色 - aircraft/jet": [
        "The white aircraft",
        "The grey aircraft",
        "The white jet",
        "The grey jet",
    ],
    "E. GT 描述 (来自 errors)": [
        "the white airplane",
        "the airplane with red tail",
        "the grey airplane",
        "the airplane with blue tail",
        "the airplane with three-color(red, yellow, blue) tail",
        "the airplane that has not taken off",
        "the airplane that is taking off",
        "the air plane with blue bottom",
    ],
    "F. 对照组 / 干扰 (top10 底线约 0.2213)": [
        "the red car",
        "The logo says the twin ports",
        "the red bus",
    ],
}


def parse_args():
    p = argparse.ArgumentParser(description="飞机图 Probing：plane 颜色与同义词")
    p.add_argument("--image", type=str, default=DEFAULT_IMAGE, help="图像路径")
    p.add_argument("--model", type=str, default="clip", choices=["clip", "siglip"])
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
    for texts in PROBING_GROUPS.values():
        prompts.extend(texts)
    return prompts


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
    prompts = get_all_prompts()
    device = args.device

    print("=" * 70)
    print("飞机图 Probing：plane 颜色 + 同义词（Base: The plane）")
    print("=" * 70)
    print(f"图像: {os.path.basename(image_path)}")
    print(f"模型: {args.model}")
    print(f"设备: {device}")
    print("参考: 当前 top10 最低 = red bus 0.2213")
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

    idx = 0
    sim_by_prompt = {}
    for group_name, texts in PROBING_GROUPS.items():
        print(group_name)
        print("-" * 70)
        for t in texts:
            s = float(sims[idx])
            sim_by_prompt[t] = s
            bar = "█" * int(round(s * 50)) + "░" * (50 - int(round(s * 50)))
            print(f"  Sim: {s:.4f}  {bar}  \"{t}\"")
            idx += 1
        print()
    assert idx == len(prompts)

    # 按相似度排序，看哪些高于/低于 0.2213
    sorted_prompts = sorted(sim_by_prompt.items(), key=lambda x: -x[1])
    print("=" * 70)
    print("全部 prompt 按 Sim 降序（红线 ≈ 0.2213）")
    print("=" * 70)
    for t, s in sorted_prompts:
        mark = "  ✓ >0.2213" if s > 0.2213 else "  ✗ ≤0.2213"
        print(f"  {s:.4f}  \"{t}\"{mark}")
    print()

    base_sim = sim_by_prompt.get("The plane")
    white_airplane_sim = sim_by_prompt.get("the white airplane")
    red_bus_sim = sim_by_prompt.get("the red bus")
    print("=" * 70)
    print("简要解读")
    print("=" * 70)
    print(f"  Base 'The plane'           Sim = {base_sim:.4f}" if base_sim is not None else "")
    print(f"  GT 'the white airplane'    Sim = {white_airplane_sim:.4f}" if white_airplane_sim is not None else "")
    print(f"  对照组 'the red bus'       Sim = {red_bus_sim:.4f}" if red_bus_sim is not None else "")
    if white_airplane_sim is not None and red_bus_sim is not None:
        if white_airplane_sim <= red_bus_sim:
            print("  → 'the white airplane' 未进 top10：其 Sim 低于或等于 red bus，检索时被挤出。")
        else:
            print("  → 'the white airplane' Sim 高于 red bus，若仍未进 top10 说明候选池中其它描述得分更高。")
    print()


if __name__ == "__main__":
    main()
