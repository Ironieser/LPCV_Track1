#!/usr/bin/env python3
"""
MobileCLIP 系列图像-文本检索评测
- MobileCLIP v1 (4种): S1, S2, B, B-LT
- MobileCLIP2 (6种): S0, S2, B, S3, S4, L-14
使用官方 open_clip 接口和 pretrained checkpoints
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


# ==================== MobileCLIP 模型配置 ====================
MOBILECLIP_CONFIGS = {
    # MobileCLIP v1 系列 (4种)
    "MobileCLIP-S0": {
        "model_name": "MobileCLIP-S0",
        "pretrained": "datacompdr",
        "params": "21.5M + 63.4M",
        "need_image_kwargs": True,
    },
    "MobileCLIP-S1": {
        "model_name": "MobileCLIP-S1",
        "pretrained": "datacompdr",
        "params": "21.5M + 63.4M",
        "need_image_kwargs": True,
    },
    "MobileCLIP-S2": {
        "model_name": "MobileCLIP-S2",
        "pretrained": "datacompdr",
        "params": "35.7M + 63.4M",
        "need_image_kwargs": True,
    },
    # "MobileCLIP-B": {
    #     "model_name": "MobileCLIP-B",
    #     "pretrained": "datacompdr",
    #     "params": "86.3M + 63.4M",
    #     "need_image_kwargs": True,
    # },
    # "MobileCLIP-B-LT": {
    #     "model_name": "MobileCLIP-B",
    #     "pretrained": "datacompdr_lt",
    #     "params": "86.3M + 63.4M (长训练)",
    #     "need_image_kwargs": True,
    # },
    
    # # MobileCLIP2 系列 (6种)
    "MobileCLIP2-S0": {
        "model_name": "MobileCLIP2-S0",
        "pretrained": "dfndr2b",
        "params": "11.4M + 63.4M",
        "need_image_kwargs": True,
    },
    # "MobileCLIP2-S2": {
    #     "model_name": "MobileCLIP2-S2",
    #     "pretrained": "dfndr2b",
    #     "params": "35.7M + 63.4M",
    #     "need_image_kwargs": True,
    # },
    # "MobileCLIP2-B": {
    #     "model_name": "MobileCLIP2-B",
    #     "pretrained": "dfndr2b",
    #     "params": "86.3M + 63.4M",
    #     "need_image_kwargs": True,
    # },
    # "MobileCLIP2-S3": {
    #     "model_name": "MobileCLIP2-S3",
    #     "pretrained": "dfndr2b",
    #     "params": "125.1M + 123.6M",
    #     "need_image_kwargs": False,  # S3 不需要 image_kwargs
    # },
    # "MobileCLIP2-S4": {
    #     "model_name": "MobileCLIP2-S4",
    #     "pretrained": "dfndr2b",
    #     "params": "321.6M + 123.6M",
    #     "need_image_kwargs": False,  # S4 不需要 image_kwargs
    # },
    # "MobileCLIP2-L-14": {
    #     "model_name": "MobileCLIP2-L-14",
    #     "pretrained": "dfndr2b",
    #     "params": "304.3M + 123.6M",
    #     "need_image_kwargs": False,  # L-14 不需要 image_kwargs
    # },
}
# ================================================


def parse_args():
    p = argparse.ArgumentParser(description="MobileCLIP Image-Text retrieval")
    p.add_argument("--data_dir", type=str, default="sample")
    p.add_argument("--img_csv", type=str, default="SampleDataset_Image_to_Textnums 1.csv")
    p.add_argument("--txt_csv", type=str, default="SampleDataset_Textnums_to_Texts 1.csv")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--log_dir", type=str, default="logs")
    p.add_argument("--output_dir", type=str, default="runs/mobileclip", help="结果根目录，每次运行会在此下创建 日期_时间 子文件夹")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--align_squash", action="store_true",
                   help="图像预处理与 run_retrieval align 一致：resize(224,224) 不裁剪 + 归一化，替代默认的 shortest_edge+center_crop")
    p.add_argument("--custom_s1_checkpoint", type=str, default=None,
                   help="LPCV Layer Imitation 训练得到的 MobileCLIP-S1 权重路径，如 LPCV2025_Track1_Winning_Solution/output/40_469.pt")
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


# ---------------------------------------------------------------------------
# MobileCLIP (open_clip) 图像预处理实际流程（open_clip/transform.py + pretrained._mccfg/_mc2cfg）
# ---------------------------------------------------------------------------
# 1. resize_mode: 来自 pretrained 配置，MobileCLIP 均为 'shortest'
# 2. 当 resize_mode='shortest' 且 image_size=224 时：
#    - Resize(224): 最短边缩到 224，长边按比例（与 HF CLIP 一致）
#    - CenterCrop(224): 中心裁 224×224
# 3. 归一化：
#    - MobileCLIP v1 (S1/S2/B/B-LT): _mccfg 中 mean=(0,0,0), std=(1,1,1)；本脚本传 image_kwargs 同此，等价于不归一化
#    - MobileCLIP2 (S3/S4/L-14): _mc2cfg 中 mean/std 为 OPENAI_DATASET_MEAN/STD，正常归一化
# 4. 与 CLIP (HF) 的异同：几何上同为「最短边→224 + center_crop 224」；归一化上 MobileCLIP v1 用 0/1，CLIP 用 mean/std。
# ---------------------------------------------------------------------------

# align_squash：仅改几何——整图 resize 到 224×224，不做 center crop；归一化用各模型自己的（不改用别的）
# v1 官方 mean=(0,0,0) std=(1,1,1)；v2 官方即 OPENAI mean/std（open_clip 内建）
MOBILECLIP_ALIGN_TARGET_SIZE = (224, 224)
MOBILECLIP_ALIGN_MEAN_V1 = np.array([0.0, 0.0, 0.0], dtype=np.float32).reshape(3, 1, 1)
MOBILECLIP_ALIGN_STD_V1 = np.array([1.0, 1.0, 1.0], dtype=np.float32).reshape(3, 1, 1)
MOBILECLIP_ALIGN_MEAN_V2 = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)   # v2 官方
MOBILECLIP_ALIGN_STD_V2 = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)


def _process_image_mobileclip_align(pil_img, target_size=(224, 224), mean_arr=None, std_arr=None):
    """仅几何：resize(224,224)，不做 center crop。归一化用传入的 mean/std（各 MobileCLIP 变体自己的）。"""
    if mean_arr is None:
        mean_arr = MOBILECLIP_ALIGN_MEAN_V1
    if std_arr is None:
        std_arr = MOBILECLIP_ALIGN_STD_V1

    img = pil_img.resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    arr = (arr - mean_arr) / std_arr
    return arr


def run_open_clip_model(model, preprocess, tokenizer, images_pil, texts, device, batch_size=32,
                        align_squash=False, align_mean=None, align_std=None):
    """适用于 OpenCLIP (MobileCLIP v1 & v2)。align_squash=True 时仅改几何：resize(224,224) 不裁剪，归一化仍用该模型自己的。"""
    model.eval()
    img_embs, txt_embs = [], []
    if align_squash:
        if align_mean is None:
            align_mean = MOBILECLIP_ALIGN_MEAN_V1
        if align_std is None:
            align_std = MOBILECLIP_ALIGN_STD_V1

    # Image
    with torch.no_grad():
        for i in range(0, len(images_pil), batch_size):
            batch_img = images_pil[i : i + batch_size]
            if align_squash:
                arrs = [_process_image_mobileclip_align(im, MOBILECLIP_ALIGN_TARGET_SIZE, align_mean, align_std) for im in batch_img]
                tensors = torch.from_numpy(np.stack(arrs)).float().to(device)
            else:
                tensors = torch.stack([preprocess(im) for im in batch_img]).to(device)
            out = model.encode_image(tensors)
            out = out / out.norm(dim=-1, keepdim=True)
            img_embs.append(out.cpu().float().numpy())
            
    # Text
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_txt = texts[i : i + batch_size]
            toks = tokenizer(batch_txt).to(device)
            out = model.encode_text(toks)
            out = out / out.norm(dim=-1, keepdim=True)
            txt_embs.append(out.cpu().float().numpy())
            
    img_embs = np.concatenate(img_embs, axis=0)
    txt_embs = np.concatenate(txt_embs, axis=0)
    return img_embs, txt_embs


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


def run_lpcv_custom_s1(ckpt_path, lpcv_root, images_pil, all_texts, device, batch_size,
                       image_to_gt_indices, log_print, run_dir):
    """
    使用 LPCV Layer Imitation 训练得到的 MobileCLIP-S1 权重做检索。
    ckpt_path: output/40_469.pt 等；lpcv_root: LPCV2025_Track1_Winning_Solution 目录。
    返回 (img_emb, txt_emb) 用于算 sim；失败返回 (None, None)，并已 log 错误。
    """
    import sys
    import copy
    # 使用 LPCV 方案自带的 mobileclip 与 compress 逻辑
    if lpcv_root not in sys.path:
        sys.path.insert(0, lpcv_root)
    try:
        import mobileclip
        from train import compress_model, GROUP1, GROUP2
    except Exception as e:
        log_print(f"❌ 无法导入 LPCV mobileclip/train: {e}")
        return None, None

    pretrained_path = os.path.join(lpcv_root, "weight", "mobileclip_s1.pt")
    if not os.path.isfile(pretrained_path):
        log_print(f"❌ 未找到 LPCV 预训练权重: {pretrained_path}")
        return None, None
    if not os.path.isfile(ckpt_path):
        log_print(f"❌ 未找到自定义 checkpoint: {ckpt_path}")
        return None, None

    try:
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

        # 图像：LPCV 预处理器 (Resize 224 + CenterCrop 224 + ToTensor，无归一化)
        img_embs = []
        with torch.no_grad():
            for i in range(0, len(images_pil), batch_size):
                batch = images_pil[i : i + batch_size]
                tensors = torch.stack([preprocess(im) for im in batch]).to(device)
                feats = full_model.encode_image(tensors, normalize=True)
                img_embs.append(feats.cpu().float().numpy())
        img_emb = np.concatenate(img_embs, axis=0)

        # 文本：逐条 tokenize 后 encode（ClipTokenizer.forward 接受单句）
        with torch.no_grad():
            txt_list = []
            for i in range(0, len(all_texts), batch_size):
                batch_txt = all_texts[i : i + batch_size]
                toks = torch.stack([tokenizer(t) for t in batch_txt]).to(device)
                feats = full_model.encode_text(toks, normalize=True)
                txt_list.append(feats.cpu().float().numpy())
        txt_emb = np.concatenate(txt_list, axis=0)

        return img_emb, txt_emb
    except Exception as e:
        log_print(f"❌ LPCV 自定义 S1 运行失败: {e}")
        import traceback
        log_print(traceback.format_exc()[:500])
        return None, None


def main():
    args = parse_args()
    
    # 创建日志目录与本次运行单独目录 runs/mobileclip/YYYYMMDD_HHMMSS/
    os.makedirs(args.log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(args.log_dir, f"mobileclip_results_{timestamp}.txt")
    run_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(run_dir, exist_ok=True)
    
    def log_print(msg):
        print(msg)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    
    log_print("="*80)
    log_print(f"MobileCLIP 系列检索评测 - {timestamp}")
    log_print("="*80)
    log_print(f"数据目录: {args.data_dir}")
    log_print(f"设备: {args.device}")
    log_print(f"Batch size: {args.batch_size}")
    if args.align_squash:
        log_print("图像预处理: align_squash（仅 resize 224×224、不做 center crop；归一化保持各模型原有）")
    log_print(f"日志文件: {log_file}")
    log_print(f"本次结果目录: {run_dir}")
    log_print("")
    
    # 检查依赖
    log_print("检查依赖...")
    try:
        import open_clip
        log_print("✅ open_clip 已安装")
    except ImportError:
        log_print("❌ open_clip 未安装 - 无法运行")
        log_print("   安装: pip install open-clip-torch")
        return
    
    try:
        from mobileclip.modules.common.mobileone import reparameterize_model
        log_print("✅ mobileclip (reparameterize) 已安装")
        has_reparameterize = True
    except ImportError:
        log_print("⚠️  mobileclip 未安装 - 将跳过 reparameterize 优化")
        log_print("   安装: pip install git+https://github.com/apple/ml-mobileclip.git")
        has_reparameterize = False
    log_print("")
    
    # 加载数据集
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
    
    results = {}
    all_model_results = {}  # 保存所有模型的详细结果
    
    # 遍历所有 MobileCLIP 模型
    import open_clip
    
    for model_name, config in MOBILECLIP_CONFIGS.items():
        log_print("="*80)
        log_print(f"模型: {model_name}")
        log_print(f"配置: {config['model_name']}")
        log_print(f"Pretrained: {config['pretrained']}")
        log_print(f"参数: {config['params']}")
        log_print("-"*80)
        
        try:
            # 根据模型类型设置 image_kwargs
            model_kwargs = {}
            if config["need_image_kwargs"]:
                model_kwargs = {"image_mean": (0, 0, 0), "image_std": (1, 1, 1)}
                log_print(f"  使用 image_kwargs: {model_kwargs}")
            
            # 加载模型
            model, _, preprocess = open_clip.create_model_and_transforms(
                config["model_name"],
                pretrained=config["pretrained"],
                **model_kwargs
            )
            tokenizer = open_clip.get_tokenizer(config["model_name"])
            model = model.to(args.device)
            model.eval()
            
            # 尝试 reparameterize（用于加速推理）
            if has_reparameterize:
                try:
                    from mobileclip.modules.common.mobileone import reparameterize_model
                    model = reparameterize_model(model)
                    log_print("  ✅ 使用 reparameterize 优化")
                except Exception as e:
                    log_print(f"  ⚠️  reparameterize 失败: {str(e)[:100]}")
            else:
                log_print("  ⚠️  跳过 reparameterize（mobileclip 未安装）")
            
            # align_squash：仅改几何（resize 224×224 不裁剪），归一化用本模型自己的
            align_mean = align_std = None
            if args.align_squash:
                if config["need_image_kwargs"]:
                    align_mean, align_std = MOBILECLIP_ALIGN_MEAN_V1, MOBILECLIP_ALIGN_STD_V1
                    log_print("  align_squash: 几何 resize 224×224，归一化 v1 原有 (0,1)")
                else:
                    align_mean, align_std = MOBILECLIP_ALIGN_MEAN_V2, MOBILECLIP_ALIGN_STD_V2
                    log_print("  align_squash: 几何 resize 224×224，归一化 v2 原有")
            
            # 编码图像和文本
            img_emb, txt_emb = run_open_clip_model(
                model, preprocess, tokenizer, images_pil, all_texts,
                args.device, args.batch_size,
                align_squash=args.align_squash, align_mean=align_mean, align_std=align_std
            )
            del model, preprocess, tokenizer
            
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
            results[model_name] = None
            all_model_results[model_name] = {
                "recall": None,
                "result_file": ""
            }
        
        torch.cuda.empty_cache()
        log_print("")
    
    # 可选：使用 LPCV Layer Imitation 训练得到的 MobileCLIP-S1 权重评估
    if args.custom_s1_checkpoint:
        ckpt_abs = os.path.abspath(args.custom_s1_checkpoint)
        lpcv_root = os.path.dirname(os.path.dirname(ckpt_abs))
        if os.path.basename(os.path.dirname(ckpt_abs)) != "output":
            lpcv_root = os.path.dirname(ckpt_abs)
        custom_name = "MobileCLIP-S1-LayerImitation"
        log_print("="*80)
        log_print(f"模型: {custom_name} (自定义 checkpoint)")
        log_print(f"Checkpoint: {args.custom_s1_checkpoint}")
        log_print(f"LPCV 根目录: {lpcv_root}")
        log_print("-"*80)
        img_emb, txt_emb = run_lpcv_custom_s1(
            ckpt_abs, lpcv_root, images_pil, all_texts, args.device, args.batch_size,
            image_to_gt_indices, log_print, run_dir
        )
        if img_emb is not None and txt_emb is not None:
            sim = img_emb @ txt_emb.T
            r10 = recall_at_k(sim, image_to_gt_indices, k=10)
            results[custom_name] = r10
            result_file = save_retrieval_results(
                images_info=image_to_textnums,
                all_texts=all_texts,
                all_text_nums=all_text_nums,
                similarity_matrix=sim,
                image_to_gt_indices=image_to_gt_indices,
                model_name=custom_name,
                output_dir=run_dir,
                k=10
            )
            all_model_results[custom_name] = {"recall": r10, "result_file": result_file}
            log_print(f"✅ Recall@10: {r10:.4f}")
            log_print(f"   详细结果: {result_file}")
        else:
            results[custom_name] = None
            all_model_results[custom_name] = {"recall": None, "result_file": ""}
        torch.cuda.empty_cache()
        log_print("")
    
    # 汇总结果
    log_print("="*80)
    log_print("最终结果汇总")
    log_print("="*80)
    log_print(f"{'模型名称':<30} {'参数量':<20} {'Recall@10':>10}")
    log_print("-"*80)
    
    summary_names = list(MOBILECLIP_CONFIGS.keys())
    if args.custom_s1_checkpoint:
        summary_names.append("MobileCLIP-S1-LayerImitation")
    for model_name in summary_names:
        r10 = results.get(model_name)
        params = MOBILECLIP_CONFIGS[model_name]["params"] if model_name in MOBILECLIP_CONFIGS else "17.4M (压缩)"
        if r10 is None:
            status = "跳过"
        else:
            status = f"{r10:.4f}"
        log_print(f"{model_name:<30} {params:<20} {status:>10}")
    
    # 保存汇总 CSV 到本次运行目录
    summary_file = os.path.join(run_dir, "summary.csv")
    save_summary_csv(all_model_results, summary_file)
    
    log_print("="*80)
    log_print(f"日志已保存到: {log_file}")
    log_print(f"本次结果目录: {run_dir}")
    log_print(f"汇总: {summary_file}")
    log_print("="*80)


if __name__ == "__main__":
    main()
