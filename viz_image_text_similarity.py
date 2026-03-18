#!/usr/bin/env python3
"""
可视化图像-文本相似度（Top-K）
支持 CLIP / SigLIP / MobileCLIP，无需 gated 权限
"""
import argparse
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


def parse_args():
    p = argparse.ArgumentParser(description="Image-Text similarity visualization (Top-K)")
    p.add_argument("--image", type=str, required=True, help="图像路径")
    p.add_argument("--texts", nargs="+", required=True, help="文本列表（空格分隔）")
    p.add_argument("--model", type=str, default="clip", choices=["clip", "siglip", "mobileclip"], help="使用的模型")
    p.add_argument("--out", type=str, default="similarity_topk.png", help="输出图像路径")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--topk", type=int, default=5, help="显示 top-K 结果")
    return p.parse_args()


def load_model(model_type, device):
    """加载指定模型"""
    if model_type == "clip":
        from transformers import CLIPProcessor, CLIPModel
        model_id = "openai/clip-vit-base-patch32"
        processor = CLIPProcessor.from_pretrained(model_id)
        model = CLIPModel.from_pretrained(model_id).to(device)
        return model, processor, "CLIP ViT-B/32"
    
    elif model_type == "siglip":
        from transformers import AutoProcessor, AutoModel
        model_id = "google/siglip-base-patch16-224"
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id).to(device)
        return model, processor, "SigLIP Base"
    
    elif model_type == "mobileclip":
        import open_clip
        model, _, preprocess = open_clip.create_model_and_transforms('MobileCLIP-S2', pretrained='datacompdr')
        tokenizer = open_clip.get_tokenizer('MobileCLIP-S2')
        model = model.to(device)
        return model, (preprocess, tokenizer), "MobileCLIP-S2"


def encode_clip(model, processor, image_pil, texts, device):
    """CLIP 编码"""
    model.eval()
    with torch.no_grad():
        img_inputs = processor(images=image_pil, return_tensors="pt").to(device)
        img_emb = model.get_image_features(**img_inputs)
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
        
        txt_inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(device)
        txt_emb = model.get_text_features(**txt_inputs)
        txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
        
        sims = (img_emb @ txt_emb.T).squeeze(0)
    return sims.cpu().numpy()


def encode_siglip(model, processor, image_pil, texts, device):
    """SigLIP 编码"""
    model.eval()
    with torch.no_grad():
        img_inputs = processor(images=image_pil, return_tensors="pt").to(device)
        img_emb = model.get_image_features(**img_inputs)
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
        
        max_len = getattr(processor.tokenizer, "model_max_length", 77)
        if max_len is None or max_len > 10000:
            max_len = 64
        txt_inputs = processor(text=texts, return_tensors="pt", padding="max_length", max_length=max_len, truncation=True).to(device)
        txt_emb = model.get_text_features(**txt_inputs)
        txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
        
        sims = (img_emb @ txt_emb.T).squeeze(0)
    return sims.cpu().numpy()


def encode_mobileclip(model, preprocessor_tok, image_pil, texts, device):
    """MobileCLIP 编码"""
    preprocess, tokenizer = preprocessor_tok
    model.eval()
    with torch.no_grad():
        img_tensor = preprocess(image_pil).unsqueeze(0).to(device)
        img_emb = model.encode_image(img_tensor)
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
        
        txt_tok = tokenizer(texts).to(device)
        txt_emb = model.encode_text(txt_tok)
        txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
        
        sims = (img_emb @ txt_emb.T).squeeze(0)
    return sims.cpu().numpy()


def visualize(image_pil, texts, similarities, topk, model_name, out_path):
    """可视化 Top-K 相似度"""
    # 获取 top-k 索引
    topk = min(topk, len(texts))
    topk_indices = np.argsort(-similarities)[:topk]
    topk_texts = [texts[i] for i in topk_indices]
    topk_sims = [similarities[i] for i in topk_indices]
    
    # 创建图表
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # 左侧：显示图像
    ax1.imshow(image_pil)
    ax1.axis('off')
    ax1.set_title("Input Image", fontsize=14, fontweight='bold')
    
    # 右侧：显示 Top-K 相似度条形图
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, topk))
    bars = ax2.barh(range(topk), topk_sims, color=colors)
    ax2.set_yticks(range(topk))
    ax2.set_yticklabels([f"{i+1}. {txt[:40]}..." if len(txt) > 40 else f"{i+1}. {txt}" 
                          for i, txt in enumerate(topk_texts)], fontsize=10)
    ax2.set_xlabel("Similarity Score", fontsize=12)
    ax2.set_title(f"Top-{topk} Text Matches ({model_name})", fontsize=14, fontweight='bold')
    ax2.set_xlim(0, 1.0)
    ax2.grid(axis='x', alpha=0.3)
    
    # 在条形图上显示数值
    for i, (bar, sim) in enumerate(zip(bars, topk_sims)):
        ax2.text(sim + 0.02, i, f"{sim:.3f}", va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"✅ 可视化已保存到：{out_path}")
    
    # 打印完整排序结果
    print(f"\n📊 完整相似度排序（{model_name}）：")
    all_indices = np.argsort(-similarities)
    for rank, idx in enumerate(all_indices, 1):
        print(f"  {rank:2d}. [{similarities[idx]:.4f}] {texts[idx]}")


def main():
    args = parse_args()
    device = args.device
    
    print(f"🔧 加载模型：{args.model} (device: {device})")
    model, processor, model_name = load_model(args.model, device)
    
    print(f"🖼️  加载图像：{args.image}")
    image_pil = Image.open(args.image).convert("RGB")
    
    print(f"📝 编码 {len(args.texts)} 条文本...")
    
    # 编码并计算相似度
    if args.model == "clip":
        sims = encode_clip(model, processor, image_pil, args.texts, device)
    elif args.model == "siglip":
        sims = encode_siglip(model, processor, image_pil, args.texts, device)
    elif args.model == "mobileclip":
        sims = encode_mobileclip(model, processor, image_pil, args.texts, device)
    
    # 可视化
    visualize(image_pil, args.texts, sims, args.topk, model_name, args.out)


if __name__ == "__main__":
    main()
