#!/usr/bin/env python3
"""
图像-文本检索评测：CLIP 和 SigLIP 系列模型
- CLIP 系列 (3种)
- SigLIP 系列 (3种)
- SigLIP2 系列 (3种)
- MobileCLIP 系列请使用 run_mobileclip_retrieval.py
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
from analyze_retrieval_errors import run_error_analysis
warnings.filterwarnings("ignore", message=".*slow image processor.*")


# ==================== 模型配置 ====================
MODEL_CONFIGS = {
    # CLIP 系列 (3种)
    "CLIP-Base-32": {
        "type": "clip",
        "model_id": "openai/clip-vit-base-patch32",
    },
    "CLIP-Base-16": {
        "type": "clip",
        "model_id": "openai/clip-vit-base-patch16",
    },
    # "CLIP-Large-14": {
    #     "type": "clip",
    #     "model_id": "openai/clip-vit-large-patch14",
    # },
    
    # # SigLIP 系列 (3种)
    # "SigLIP-Base": {
    #     "type": "siglip",
    #     "model_id": "google/siglip-base-patch16-224",
    # },
    # "SigLIP-Large": {
    #     "type": "siglip",
    #     "model_id": "google/siglip-large-patch16-384",
    # },
    # "SigLIP-SO400M": {
    #     "type": "siglip",
    #     "model_id": "google/siglip-so400m-patch14-384",
    # },
    
    # # SigLIP2 系列 (3种)
    # "SigLIP2-Base": {
    #     "type": "siglip",
    #     "model_id": "google/siglip2-base-patch16-224",
    # },
    # "SigLIP2-Large": {
    #     "type": "siglip",
    #     "model_id": "google/siglip2-large-patch16-384",
    # },
    # "SigLIP2-SO400M": {
    #     "type": "siglip",
    #     "model_id": "google/siglip2-so400m-patch14-384",
    # },
}
# ================================================


def parse_args():
    p = argparse.ArgumentParser(description="Image-Text retrieval Recall@10")
    p.add_argument("--data_dir", type=str, default="sample", help="根目录，下有 Image_to_Textnums CSV、Textnums_to_Texts CSV、images/default/")
    p.add_argument("--img_csv", type=str, default="SampleDataset_Image_to_Textnums.csv")
    p.add_argument("--txt_csv", type=str, default="SampleDataset_Textnums_to_Texts.csv")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--log_dir", type=str, default="logs", help="日志保存目录")
    p.add_argument("--output_dir", type=str, default="runs/clip_siglip", help="结果根目录，每次运行会在此下创建 日期_时间 子文件夹")
    p.add_argument("--no_clip_align_official", action="store_true",
                   help="禁用 CLIP 与 official 预处理对齐（默认开启 align：resize(224,224)+mean/std、文本 max_length=77，性能更高）")
    p.add_argument("--no_bad_case", action="store_true", help="跑完后不统计 bad case（默认会统计并写入 run_dir/errors_by_model/）")
    return p.parse_args()


def load_csvs(data_dir, img_csv, txt_csv):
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
    img_dir = os.path.join(data_dir, "images", "default")
    images = []
    for name in image_names:
        path = os.path.join(img_dir, name)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        images.append(Image.open(path).convert("RGB"))
    return images


# 与 run_official_baseline 一致时的 CLIP 图像归一化常数（与 HF OPENAI_CLIP_MEAN/STD 数值相同）
CLIP_IMAGE_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
CLIP_IMAGE_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)

# 全交给 CLIPProcessor 时（align_official=False）的实际操作（HuggingFace image_processing_clip.py）：
# 1. resize: size={"shortest_edge": 224}，即最短边缩到 224，长边按比例缩放（并非先 256 再 crop）
# 2. center_crop: crop_size=224，在 resize 后的图上中心裁 224×224
# 3. rescale: rescale_factor=1/255
# 4. normalize: image_mean=OPENAI_CLIP_MEAN, image_std=OPENAI_CLIP_STD（与上面常数一致）
# 与 align_official 的差异：我们只做 resize(224,224) 无 crop；HF 是 shortest_edge→224 + center_crop 224×224。


def _process_image_align_official(pil_img, target_size=(224, 224)):
    """与 run_official_baseline standard 一致：resize(224,224) + (x/255-mean)/std"""
    img = pil_img.resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    arr = (arr - CLIP_IMAGE_MEAN) / CLIP_IMAGE_STD
    return arr


def _clip_emb_tensor(out):
    """兼容 transformers 返回 tensor 或 BaseModelOutputWithPooling：统一得到 embedding 张量。避免对多元素 tensor 做 bool 判断。"""
    if isinstance(out, torch.Tensor):
        return out
    if isinstance(out, (tuple, list)):
        return out[0]
    p = getattr(out, "pooler_output", None)
    if p is not None:
        return p
    return getattr(out, "last_hidden_state", out)


def run_clip(processor, model, images_pil, texts, device, batch_size=32, align_official=False):
    model.eval()
    img_embs, txt_embs = [], []
    with torch.no_grad():
        if align_official:
            # 与 run_official_baseline 完全一致：resize(224,224)+mean/std，文本 max_length=77
            images_nchw = [_process_image_align_official(im) for im in images_pil]
            tokenizer = processor.tokenizer
            text_ids = tokenizer(
                texts,
                padding="max_length",
                truncation=True,
                max_length=77,
                return_tensors="pt",
            )["input_ids"]
            for i in range(0, len(images_nchw), batch_size):
                batch = torch.from_numpy(np.stack(images_nchw[i : i + batch_size])).float().to(device)
                out = model.get_image_features(pixel_values=batch)
                out = _clip_emb_tensor(out)
                out = out / out.norm(dim=-1, keepdim=True)
                img_embs.append(out.cpu().float().numpy())
            for i in range(0, len(text_ids), batch_size):
                batch = text_ids[i : i + batch_size].to(device)
                out = model.get_text_features(input_ids=batch)
                out = _clip_emb_tensor(out)
                out = out / out.norm(dim=-1, keepdim=True)
                txt_embs.append(out.cpu().float().numpy())
        else:
            for i in range(0, len(images_pil), batch_size):
                batch_img = images_pil[i : i + batch_size]
                inputs = processor(images=batch_img, return_tensors="pt", padding=True).to(device)
                out = model.get_image_features(**inputs)
                out = _clip_emb_tensor(out)
                out = out / out.norm(dim=-1, keepdim=True)
                img_embs.append(out.cpu().float().numpy())
            for i in range(0, len(texts), batch_size):
                batch_txt = texts[i : i + batch_size]
                inputs = processor(text=batch_txt, return_tensors="pt", padding=True, truncation=True).to(device)
                out = model.get_text_features(**inputs)
                out = _clip_emb_tensor(out)
                out = out / out.norm(dim=-1, keepdim=True)
                txt_embs.append(out.cpu().float().numpy())
    img_embs = np.concatenate(img_embs, axis=0)
    txt_embs = np.concatenate(txt_embs, axis=0)
    return img_embs, txt_embs


def run_siglip(processor, model, images_pil, texts, device, batch_size=32):
    model.eval()
    img_embs, txt_embs = [], []
    with torch.no_grad():
        for i in range(0, len(images_pil), batch_size):
            batch_img = images_pil[i : i + batch_size]
            inputs = processor(images=batch_img, return_tensors="pt").to(device)
            out = model.get_image_features(**inputs)
            out = _clip_emb_tensor(out)
            out = out / out.norm(dim=-1, keepdim=True)
            img_embs.append(out.cpu().float().numpy())
        max_len = getattr(processor.tokenizer, "model_max_length", 77)
        if max_len is None or max_len > 10000:  # 防止 overflow
            max_len = 64
        for i in range(0, len(texts), batch_size):
            batch_txt = texts[i : i + batch_size]
            inputs = processor(text=batch_txt, return_tensors="pt", padding="max_length", max_length=max_len, truncation=True).to(device)
            out = model.get_text_features(**inputs)
            out = _clip_emb_tensor(out)
            out = out / out.norm(dim=-1, keepdim=True)
            txt_embs.append(out.cpu().float().numpy())
    img_embs = np.concatenate(img_embs, axis=0)
    txt_embs = np.concatenate(txt_embs, axis=0)
    return img_embs, txt_embs

 
def recall_at_k(sim, image_to_gt_text_indices, k=10):
    """sim: (n_images, n_texts). image_to_gt_text_indices: list of set of int (index into text list)."""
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


def main():
    args = parse_args()
    data_dir = args.data_dir
    device = args.device
    
    # 创建日志目录
    os.makedirs(args.log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(args.log_dir, f"retrieval_results_{timestamp}.txt")
    
    def log_print(msg):
        """同时打印到终端和写入日志文件"""
        print(msg)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    
    # 本次运行单独目录：runs/clip_siglip/YYYYMMDD_HHMMSS/
    run_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(run_dir, exist_ok=True)

    log_print("="*80)
    log_print(f"CLIP & SigLIP 检索评测 - {timestamp}")
    log_print("="*80)
    log_print(f"数据目录: {data_dir}")
    log_print(f"设备: {device}")
    log_print(f"日志文件: {log_file}")
    log_print(f"本次结果目录: {run_dir}")
    log_print("")

    log_print("加载数据集...")
    image_to_textnums, num_to_text, all_text_nums, all_texts = load_csvs(data_dir, args.img_csv, args.txt_csv)
    image_names = [x[0] for x in image_to_textnums]
    num_to_idx = {n: i for i, n in enumerate(all_text_nums)}
    image_to_gt_indices = [set(num_to_idx[n] for n in nums if n in num_to_idx) for _, nums in image_to_textnums]

    images_pil = load_images(data_dir, image_names)
    n_img, n_txt = len(images_pil), len(all_texts)
    log_print(f"图像数: {n_img}, 文本数: {n_txt}")
    log_print("")

    results = {}
    all_model_results = {}  # 保存所有模型的详细结果
    
    # 遍历所有模型配置
    for model_name, config in MODEL_CONFIGS.items():
        log_print("="*80)
        log_print(f"模型: {model_name}")
        log_print(f"类型: {config['type']}")
        if 'model_id' in config:
            log_print(f"配置: {config['model_id']}")
        elif 'model_name' in config:
            log_print(f"配置: {config['model_name']}")
        log_print("-"*80)
        
        try:
            if config["type"] == "clip":
                # CLIP 模型（默认与 official 对齐，性能更高）
                try:
                    from transformers import CLIPProcessor, CLIPModel
                except ImportError as ie:
                    if "mistral_common" in str(ie) or "get_one_valid_tokenizer_file" in str(ie):
                        raise ImportError(
                            "transformers 与 mistral_common 版本不兼容。请尝试：\n"
                            "  pip install -U transformers mistral-common\n"
                            "或临时卸载 Mistral 依赖： pip uninstall mistral-common"
                        ) from ie
                    raise
                clip_align_official = not args.no_clip_align_official
                if clip_align_official:
                    log_print("  [CLIP 与 official 对齐: resize(224,224)+mean/std, 文本 max_length=77]")
                processor = CLIPProcessor.from_pretrained(config["model_id"])
                model = CLIPModel.from_pretrained(config["model_id"]).to(device)
                img_emb, txt_emb = run_clip(processor, model, images_pil, all_texts, device, align_official=clip_align_official)
                del model, processor
                
            elif config["type"] == "siglip":
                # SigLIP / SigLIP2 模型
                from transformers import AutoProcessor, AutoModel
                processor = AutoProcessor.from_pretrained(config["model_id"])
                model = AutoModel.from_pretrained(config["model_id"]).to(device)
                img_emb, txt_emb = run_siglip(processor, model, images_pil, all_texts, device)
                del model, processor
            
            # 计算相似度和 Recall
            sim = img_emb @ txt_emb.T
            r10 = recall_at_k(sim, image_to_gt_indices, k=10)
            results[model_name] = r10
            
            # 保存详细检索结果到本次运行目录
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
            all_model_results[model_name] = {
                "recall": r10,
                "result_file": result_file
            }
            
            log_print(f"✅ Recall@10: {r10:.4f}")
            log_print(f"   详细结果: {result_file}")
            
        except Exception as e:
            log_print(f"❌ 失败: {str(e)[:200]}")
            results[model_name] = 0.0
            all_model_results[model_name] = {
                "recall": None,
                "result_file": ""
            }
        
        torch.cuda.empty_cache()
        log_print("")

    # 汇总结果
    log_print("="*80)
    log_print("最终结果汇总")
    log_print("="*80)
    log_print(f"{'模型名称':<25} {'Recall@10':>10}")
    log_print("-"*80)
    
    for model_name, r10 in results.items():
        log_print(f"{model_name:<25} {r10:>10.4f}")
    
    # 保存汇总 CSV 到本次运行目录
    summary_file = os.path.join(run_dir, "summary.csv")
    save_summary_csv(all_model_results, summary_file)
    
    # 默认跑完顺便统计 bad case（按模型错误、共同错误、最佳模型错误）
    if not args.no_bad_case:
        log_print("")
        log_print("Bad case 统计（按模型 / 共同错误 / 最佳模型错误）...")
        run_error_analysis(run_dir, log_print=log_print)
    
    log_print("="*80)
    log_print(f"日志已保存到: {log_file}")
    log_print(f"本次结果目录: {run_dir}")
    log_print(f"汇总: {summary_file}")
    log_print("="*80)


if __name__ == "__main__":
    main()
