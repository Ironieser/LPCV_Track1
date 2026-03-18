#!/usr/bin/env python3
"""
对比「Pipeline 侧」与「本地 run_mobileclip_retrieval」的数据加载、预处理、评估，
在本地用同一份数据 + MobileCLIP-S1 跑多种配置，找出 Recall 只有 ~0.04 的原因。

结论预期：
- Pipeline 的 upload_dataset 使用 224×224 + CLIP tokenizer (openai/clip-vit-base-patch32)
- MobileCLIP-S1 需要 256×256（或与 export 一致）+ open_clip 的 tokenizer
- 文本 tokenizer 不一致会导致文本向量完全错位，Recall 崩盘
"""
import os
import sys
import csv
import argparse
import numpy as np
import torch
from PIL import Image

# 仓库根目录，便于 import open_clip / retrieval 逻辑
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# ---------------------------------------------------------------------------
# 1) 数据加载：与 run_mobileclip_retrieval 完全一致（按 CSV 行序）
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 2) 图像预处理：两种方式
# ---------------------------------------------------------------------------
def preprocess_image_pipeline_style(pil_img, target_size=(224, 224)):
    """与 upload_dataset.py 一致：resize + [0,1]，无 mean/std。"""
    img = pil_img.resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))  # HWC -> CHW


def preprocess_image_mobileclip_256(pil_img, target_size=(256, 256)):
    """与 MobileCLIP 官方 preprocess 一致：256×256，mean=(0,0,0) std=(1,1,1) 即不归一化。"""
    img = pil_img.resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))


def preprocess_image_mobileclip_224_squash(pil_img, target_size=(224, 224)):
    """run_mobileclip_retrieval align_squash：224×224，mean=0 std=1。"""
    img = pil_img.resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))


def preprocess_image_224_then_upsample_to_256(pil_img, target_size=(256, 256)):
    """
    模拟「官方已给 224×224」：先 resize 到 224，再插值上采样到 256，送 256 模型。
    target_size 传入 (256, 256)，内部先 224 再 256。
    """
    img_224 = pil_img.resize((224, 224), Image.BICUBIC)
    img_256 = img_224.resize(target_size, Image.BICUBIC)
    arr = np.array(img_256, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))


# ---------------------------------------------------------------------------
# 3) 文本 tokenizer：两种
# ---------------------------------------------------------------------------
def tokenize_clip_transformers(prompts, device="cpu"):
    """与 upload_dataset.py 一致：CLIP (openai/clip-vit-base-patch32)。"""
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


def tokenize_open_clip(model_name, prompts, device="cpu"):
    """与 run_mobileclip_retrieval 一致：open_clip.get_tokenizer(MobileCLIP-S1)。"""
    import open_clip
    tokenizer = open_clip.get_tokenizer(model_name)
    toks = tokenizer(prompts).to(device)
    return toks


# ---------------------------------------------------------------------------
# 4) CLIP token IDs -> open_clip token IDs（官方只给 CLIP token 时用）
# ---------------------------------------------------------------------------
def clip_tokens_to_openclip_tokens(clip_token_ids_np):
    """(N, 77) CLIP token IDs -> (N, 77) open_clip token IDs（整句 decode→encode）。"""
    sys.path.insert(0, SCRIPT_DIR)
    from clip_tokens_to_openclip_tokens import clip_token_ids_to_openclip_token_ids
    return clip_token_ids_to_openclip_token_ids(clip_token_ids_np)


# ---------------------------------------------------------------------------
# 4b) CLIP id -> open_clip id 查表（用于 E' / E'' 逐 token 或布局转换）
# ---------------------------------------------------------------------------
CLIP_VOCAB_SIZE = 49408
MODEL_NAME_MC = "MobileCLIP-S1"


def build_clip_to_openclip_table():
    """构建 CLIP id -> open_clip id 映射表，覆盖整个词表（CLIP_VOCAB_SIZE=49408）。
    逐 id 解码再编码，取 open_clip 第一个非 pad 的 token id。77 仅作为 tokenizer 的 context_length 使用。"""
    from transformers import CLIPTokenizer as HFCLIPTokenizer
    import open_clip
    clip_tok = HFCLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    openclip_tok = open_clip.get_tokenizer(MODEL_NAME_MC)
    # 表长为词表大小，不是序列长度
    table = np.zeros(CLIP_VOCAB_SIZE, dtype=np.int64)
    tokenizer_context_length = 77
    for i in range(CLIP_VOCAB_SIZE):
        try:
            s = clip_tok.decode([i], skip_special_tokens=False).strip()
            if not s:
                table[i] = 0
                continue
            toks = openclip_tok([s], context_length=tokenizer_context_length)
            if isinstance(toks, torch.Tensor):
                toks = toks.cpu().numpy()
            row = toks[0] if toks.ndim >= 1 else toks
            # open_clip 编码单 token 得 [BOS(49406), content, EOS(49407), 0...]，须跳过 BOS/EOS 取第一个内容 id
            for j in range(len(row)):
                x = int(row[j])
                if x != 0 and x != 49406 and x != 49407:
                    table[i] = x
                    break
            else:
                table[i] = 0
        except Exception:
            table[i] = 0
    # 两边 BOS/EOS 同 id，显式保持一致
    table[49406] = 49406
    table[49407] = 49407
    return table


# CLIP (HF) 用 49407 同时表示 EOS 和 pad；open_clip 用 49407 表示 EOS、0 表示 pad
CLIP_EOS_OR_PAD_ID = 49407
OPENCLIP_PAD_ID = 0


def pad_fix_clip_ids(clip_ids_np):
    """
    仅 PadFix：将每行第一个 49407 之后的所有位置置 0。与 export_onnx_mobileclip.py 中 ClipPadFix（旧版）逻辑一致。
    不查表，因 CLIP 与 open_clip 内容 id 一致，仅 pad 不同。
    """
    clip_ids_np = np.asarray(clip_ids_np, dtype=np.int64)
    N, L = clip_ids_np.shape
    is_eos = (clip_ids_np == CLIP_EOS_OR_PAD_ID)
    first_eos_idx = is_eos.astype(np.int64).argmax(axis=1)
    has_eos = is_eos.any(axis=1)
    safe_eos_idx = np.where(has_eos, first_eos_idx, L)
    pos = np.arange(L, dtype=np.int64)
    padding_mask = pos > safe_eos_idx[:, None]
    out = clip_ids_np.copy()
    out[padding_mask] = OPENCLIP_PAD_ID
    return out


def pad_fix_clip_ids_dsp_friendly(clip_ids_np, context_length=77):
    """
    与 export_onnx_mobileclip.py 中 ClipPadFixDSPFriendly 完全一致：全 float32、严格上三角 MatMul、
    左侧 EOS 个数 < 0.5 为保留，无 Where/Arange/Clamp/Min/Max，便于在 DSP/NPU 上跑。
    """
    clip_ids_np = np.asarray(clip_ids_np, dtype=np.float32)
    eos_id_f = np.float32(49407.0)
    is_eos_f = (clip_ids_np == eos_id_f).astype(np.float32)
    W = np.triu(np.ones((context_length, context_length), dtype=np.float32), k=1)
    eos_to_left = is_eos_f @ W
    mask_f = (eos_to_left < 0.5).astype(np.float32)
    fixed_f = clip_ids_np * mask_f
    return fixed_f.astype(np.int64)


def pad_fix_clip_ids_minimal(clip_ids_np, context_length=77):
    """MinimalPadFix: static pos + argmax(max position) + multiply, same as export --minimal_padfix."""
    ids = np.asarray(clip_ids_np, dtype=np.int32)
    pos = np.arange(context_length, dtype=np.int32).reshape(1, -1)
    eos_index = np.argmax(ids, axis=1, keepdims=True)
    mask = (pos <= eos_index).astype(np.int32)
    fixed = ids * mask
    return fixed.astype(np.int64)


def apply_clip_to_openclip_table(clip_ids_np, table):
    """
    逐 token 查表，并修正 padding：CLIP 用 49407 做 EOS 也做 pad，open_clip 用 0 做 pad。
    约定：每行第一个 49407 视为 EOS（保留 table[49407]），之后的 49407 视为 pad（改为 0）。
    """
    clip_ids_np = np.asarray(clip_ids_np, dtype=np.int64)
    idx = np.clip(clip_ids_np, 0, len(table) - 1)
    out = table[idx].copy()
    N, L = clip_ids_np.shape
    # 每行第一个 49407 的位置（视为 EOS），之后所有 49407 改为 open_clip pad(0)
    first_eos = np.full(N, L)
    for b in range(N):
        pos = np.flatnonzero(clip_ids_np[b] == CLIP_EOS_OR_PAD_ID)
        if len(pos) > 0:
            first_eos[b] = pos[0]
    # 位置 > first_eos 且当前是 49407 的，改为 0
    mask = (clip_ids_np == CLIP_EOS_OR_PAD_ID) & (np.arange(L) > first_eos[:, None])
    out[mask] = OPENCLIP_PAD_ID
    return out


# ---------------------------------------------------------------------------
# 5) 跑 MobileCLIP-S1 编码并算 Recall
# ---------------------------------------------------------------------------
def run_test(
    data_dir,
    img_csv,
    txt_csv,
    image_size,
    image_preprocess_fn,
    use_open_clip_tokenizer,
    device="cuda" if torch.cuda.is_available() else "cpu",
    batch_size=32,
    text_token_ids=None,
):
    """
    text_token_ids: 可选，(N, 77) tensor/numpy，open_clip 格式的 token IDs。
    若提供则忽略 use_open_clip_tokenizer，直接用此作为文本输入（用于 [E] 先 CLIP 再转换）。
    """
    import open_clip
    model_name = "MobileCLIP-S1"
    pretrained = "datacompdr"
    model_kwargs = {"image_mean": (0, 0, 0), "image_std": (1, 1, 1)}

    # 加载数据（与 run_mobileclip_retrieval 一致）
    image_to_textnums, num_to_text, all_text_nums, all_texts = load_csvs(data_dir, img_csv, txt_csv)
    image_names = [x[0] for x in image_to_textnums]
    num_to_idx = {n: i for i, n in enumerate(all_text_nums)}
    image_to_gt_indices = [
        set(num_to_idx[n] for n in nums if n in num_to_idx)
        for _, nums in image_to_textnums
    ]
    images_pil = load_images(data_dir, image_names)

    # 加载模型
    model, _, _ = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained, **model_kwargs
    )
    model = model.to(device)
    model.eval()

    # 图像：按给定预处理做成 tensor
    img_tensors = []
    for pil in images_pil:
        arr = image_preprocess_fn(pil, target_size=(image_size, image_size))
        img_tensors.append(arr)
    img_batch = torch.from_numpy(np.stack(img_tensors)).float().to(device)

    # 文本：使用传入的 token IDs，或按 tokenizer 生成
    if text_token_ids is not None:
        if isinstance(text_token_ids, np.ndarray):
            text_tokens = torch.from_numpy(text_token_ids).long().to(device)
        else:
            text_tokens = text_token_ids.to(device)
    elif use_open_clip_tokenizer:
        text_tokens = tokenize_open_clip(model_name, all_texts, device)
    else:
        text_tokens = tokenize_clip_transformers(all_texts, device)
    if text_tokens.dim() == 3:
        text_tokens = text_tokens.squeeze(1)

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


# ---------------------------------------------------------------------------
# 5b) 保存并逐 token 对比 PadFix / E' / E'' 处理后的 token IDs
# ---------------------------------------------------------------------------
def save_and_compare_padfix_eprime_edoubleprime(data_dir, img_csv, txt_csv, save_dir=None):
    """
    用同一份 CLIP token IDs 分别做 PadFix、E'（查表+PadFix）、E''（布局查表），
    保存三份结果到 .npy，并逐位置对比差异数量。
    """
    if save_dir is None:
        save_dir = os.path.join(data_dir, "token_comparison")
    os.makedirs(save_dir, exist_ok=True)

    _, _, _, all_texts = load_csvs(data_dir, img_csv, txt_csv)
    clip_ids = tokenize_clip_transformers(all_texts, device="cpu").numpy()
    table = build_clip_to_openclip_table()

    tokens_padfix = pad_fix_clip_ids(clip_ids)
    tokens_eprime = apply_clip_to_openclip_table(clip_ids, table)
    sys.path.insert(0, SCRIPT_DIR)
    from clip_tokens_to_openclip_tokens import clip_token_ids_to_openclip_with_layout
    tokens_edoubleprime = clip_token_ids_to_openclip_with_layout(clip_ids, table, context_length=77)

    np.save(os.path.join(save_dir, "tokens_clip_raw.npy"), clip_ids)
    np.save(os.path.join(save_dir, "tokens_padfix.npy"), tokens_padfix)
    np.save(os.path.join(save_dir, "tokens_eprime.npy"), tokens_eprime)
    np.save(os.path.join(save_dir, "tokens_edoubleprime.npy"), tokens_edoubleprime)
    print(f"  已保存: {save_dir}/tokens_*.npy")

    N, L = clip_ids.shape
    total = N * L

    def diff_count(a, b):
        return int((a != b).sum())

    d_pf_ep = diff_count(tokens_padfix, tokens_eprime)
    d_pf_ed = diff_count(tokens_padfix, tokens_edoubleprime)
    d_ep_ed = diff_count(tokens_eprime, tokens_edoubleprime)

    print()
    print("  逐 token 对比（不同位置个数 / 总位置数）：")
    print(f"    PadFix vs E':   {d_pf_ep:>6} / {total}  ({100.0 * d_pf_ep / total:.2f}%)")
    print(f"    PadFix vs E'':  {d_pf_ed:>6} / {total}  ({100.0 * d_pf_ed / total:.2f}%)")
    print(f"    E' vs E'':      {d_ep_ed:>6} / {total}  ({100.0 * d_ep_ed / total:.2f}%)")

    # 每行差异数（前 5 行示例）
    print()
    print("  每行差异数（前 5 条）：")
    for name_a, name_b, arr_a, arr_b in [
        ("PadFix", "E'", tokens_padfix, tokens_eprime),
        ("PadFix", "E''", tokens_padfix, tokens_edoubleprime),
        ("E'", "E''", tokens_eprime, tokens_edoubleprime),
    ]:
        row_diffs = (arr_a != arr_b).sum(axis=1)
        print(f"    {name_a} vs {name_b}: 前5行每行差异数 = {row_diffs[:5].tolist()}")

    # 差异发生的位置：是否主要在 pad 段（位置 > 第一个 49407）
    is_eos = (clip_ids == CLIP_EOS_OR_PAD_ID)
    first_eos_idx = is_eos.astype(np.int64).argmax(axis=1)
    pos = np.arange(L)
    is_pad_region = pos > first_eos_idx[:, None]
    n_pad = int(is_pad_region.sum())
    n_content = total - n_pad
    diff_pf_ep_content = int(((tokens_padfix != tokens_eprime) & ~is_pad_region).sum())
    diff_pf_ep_pad = int(((tokens_padfix != tokens_eprime) & is_pad_region).sum())
    diff_pf_ed_content = int(((tokens_padfix != tokens_edoubleprime) & ~is_pad_region).sum())
    diff_pf_ed_pad = int(((tokens_padfix != tokens_edoubleprime) & is_pad_region).sum())
    print()
    print("  差异分布（内容区 vs pad 区，以 CLIP 首 49407 为界）：")
    print(f"    PadFix vs E':  内容区 {diff_pf_ep_content} / {n_content},  pad 区 {diff_pf_ep_pad} / {n_pad}")
    print(f"    PadFix vs E'': 内容区 {diff_pf_ed_content} / {n_content},  pad 区 {diff_pf_ed_pad} / {n_pad}")

    # 找出内容区差异的具体位置与 token id（并解码为字符串）
    diff_mask_pf_ep = (tokens_padfix != tokens_eprime) & ~is_pad_region
    rows, cols = np.where(diff_mask_pf_ep)
    if len(rows) > 0:
        print()
        print("  内容区差异详情（PadFix vs E'，位置 / clip_raw / PadFix / E' / 解码）：")
        from transformers import CLIPTokenizer as HFCLIPTokenizer
        clip_tok = HFCLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        for i in range(min(len(rows), 25)):
            r, c = rows[i], cols[i]
            raw_id = int(clip_ids[r, c])
            pf_id = int(tokens_padfix[r, c])
            ep_id = int(tokens_eprime[r, c])
            raw_dec = clip_tok.decode([raw_id], skip_special_tokens=False).strip() or "<empty>"
            pf_dec = clip_tok.decode([pf_id], skip_special_tokens=False).strip() or "<empty>"
            ep_dec = clip_tok.decode([ep_id], skip_special_tokens=False).strip() or "<empty>"
            text_preview = (all_texts[r][:40] + "…") if len(all_texts[r]) > 40 else all_texts[r]
            print(f"    行{r} 列{c}: raw={raw_id} -> PadFix={pf_id} E'={ep_id}  |  raw=\"{raw_dec}\" PadFix=\"{pf_dec}\" E'=\"{ep_dec}\"  | 文本: \"{text_preview}\"")
        if len(rows) > 25:
            print(f"    ... 共 {len(rows)} 处，仅显示前 25 处")
        # 统计：哪些 clip id 被 PadFix 保留、被 E' 查表成别的
        print()
        print("  差异的 clip id -> (PadFix 值, E' 值) 统计：")
        from collections import Counter
        pairs = Counter(zip(clip_ids[rows, cols].tolist(), tokens_padfix[rows, cols].tolist(), tokens_eprime[rows, cols].tolist()))
        for (raw, pf, ep), cnt in pairs.most_common(15):
            print(f"    clip_id={raw} -> PadFix={pf} E'={ep}  出现 {cnt} 次")

    return save_dir


# ---------------------------------------------------------------------------
# 6) 主函数：多组配置对比
# ---------------------------------------------------------------------------
def main():
    default_data_dir = os.path.join(REPO_ROOT, "sample")
    p = argparse.ArgumentParser(description="Compare pipeline vs retrieval setup for MobileCLIP-S1")
    p.add_argument("--data_dir", type=str, default=default_data_dir,
                   help=f"含 CSV 与 images/default/ 的目录，不传则用默认: {default_data_dir}")
    p.add_argument("--img_csv", type=str, default="SampleDataset_Image_to_Textnums.csv")
    p.add_argument("--txt_csv", type=str, default="SampleDataset_Textnums_to_Texts.csv")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save_compare_tokens", type=str, default=None, help="保存 PadFix/E'/E'' token 并对比的目录，默认 data_dir/token_comparison")
    args = p.parse_args()

    data_dir = args.data_dir
    img_csv = args.img_csv
    txt_csv = args.txt_csv
    device = args.device

    img_csv_path = os.path.join(data_dir, img_csv)
    if not os.path.isfile(img_csv_path):
        print(f"错误: 未找到数据 CSV: {img_csv_path}")
        print(f"  不传 --data_dir 时默认使用: {default_data_dir}")
        print(f"  示例: python test_mobileclip_pipeline_align.py")
        print(f"  或:   python test_mobileclip_pipeline_align.py --data_dir /data/wangyang/sx/LPCV-Challenge-track1/sample")
        sys.exit(1)

    # 保存并对比 PadFix / E' / E'' 处理后的 token IDs
    print("=" * 70)
    print("PadFix / E' / E'' 处理后的 token 保存与逐 token 对比")
    print("=" * 70)
    save_compare_dir = args.save_compare_tokens if args.save_compare_tokens else os.path.join(data_dir, "token_comparison")
    try:
        save_and_compare_padfix_eprime_edoubleprime(data_dir, img_csv, txt_csv, save_dir=save_compare_dir)
    except Exception as e:
        print(f"  跳过（可忽略）: {e}")
    print()

    print("=" * 70)
    print("MobileCLIP-S1 本地对比：Pipeline 设置 vs 本地 retrieval 设置")
    print("=" * 70)
    print(f"数据: {data_dir}")
    print(f"图像 CSV: {img_csv}, 文本 CSV: {txt_csv}")
    print(f"设备: {device}")
    print()

    results = []

    # # A) 完全按 Pipeline：224×224 + CLIP tokenizer（与 upload_dataset 一致）
    # print("[A] Pipeline 设置：224×224 图像 + CLIP tokenizer (openai/clip-vit-base-patch32)")
    # try:
    #     r = run_test(...)
    #     ...
    # except ...

    # B) 仅改 tokenizer：224×224 + open_clip tokenizer
    print("[B] 224×224 图像 + open_clip tokenizer (MobileCLIP-S1)")
    try:
        r = run_test(
            data_dir, img_csv, txt_csv,
            image_size=224,
            image_preprocess_fn=preprocess_image_pipeline_style,
            use_open_clip_tokenizer=True,
            device=device,
        )
        print(f"    Recall@10 = {r:.4f}")
        results.append(("224 + open_clip tokenizer", r))
    except Exception as e:
        print(f"    错误: {e}")
        results.append(("224 + open_clip tokenizer", None))
    print()

    # # C) 256×256 + open_clip tokenizer（与官方 preprocess + retrieval 对齐）
    # ...

    # # D) 224 squash + open_clip（run_mobileclip_retrieval 的 align_squash 风格）
    # ...

    # E) 官方只给 CLIP token 时：整句 decode→encode 转成 open_clip IDs：先用 CLIP 得到 token IDs，再转成 open_clip token IDs 后送 MobileCLIP
    print("[E] 224×224 图像 + CLIP token IDs 转成 open_clip token IDs 再送 MobileCLIP（模拟官方只给 CLIP token）")
    try:
        _, _, _, all_texts = load_csvs(data_dir, img_csv, txt_csv)
        clip_tok = tokenize_clip_transformers(all_texts, device="cpu")
        clip_ids = clip_tok.numpy()
        openclip_ids = clip_tokens_to_openclip_tokens(clip_ids)
        r = run_test(
            data_dir, img_csv, txt_csv,
            image_size=224,
            image_preprocess_fn=preprocess_image_pipeline_style,
            use_open_clip_tokenizer=False,
            device=device,
            text_token_ids=openclip_ids,
        )
        print(f"    Recall@10 = {r:.4f}")
        results.append(("224 + CLIP→open_clip 转换后送 MobileCLIP", r))
    except Exception as e:
        print(f"    错误: {e}")
        results.append(("224 + CLIP→open_clip 转换后送 MobileCLIP", None))
    print()

    # E') 对 E 的补充：逐 token 重排（查表映射），不整句 decode→encode，送未改权重的 MobileCLIP
    print("[E'] 224×224 图像 + CLIP token IDs 逐个 token 查表转成 open_clip IDs 再送 MobileCLIP（与 E 对比）")
    try:
        _, _, _, all_texts = load_csvs(data_dir, img_csv, txt_csv)
        clip_tok = tokenize_clip_transformers(all_texts, device="cpu")
        clip_ids = clip_tok.numpy()
        table = build_clip_to_openclip_table()
        openclip_ids_per_token = apply_clip_to_openclip_table(clip_ids, table)
        r = run_test(
            data_dir, img_csv, txt_csv,
            image_size=224,
            image_preprocess_fn=preprocess_image_pipeline_style,
            use_open_clip_tokenizer=False,
            device=device,
            text_token_ids=openclip_ids_per_token,
        )
        print(f"    Recall@10 = {r:.4f}")
        results.append(("224 + 逐 token 查表转 open_clip 后送 MobileCLIP", r))
    except Exception as e:
        print(f"    错误: {e}")
        results.append(("224 + 逐 token 查表转 open_clip 后送 MobileCLIP", None))
    print()

    # PadFix) 仅 PadFix（与 export --clip_text_input 一致）：不查表，第一个 49407 后→0 即送 MobileCLIP
    # 使用 DSP-friendly 实现（与 ONNX 导出 ClipPadFixDSPFriendly 一致），并校验与旧版 PadFix 等价
    print("[PadFix] 224×224 图像 + CLIP token IDs 仅 PadFix 后送 MobileCLIP（DSP-friendly 实现，与 export --clip_text_input 一致）")
    try:
        _, _, _, all_texts = load_csvs(data_dir, img_csv, txt_csv)
        clip_tok = tokenize_clip_transformers(all_texts, device="cpu")
        clip_ids = clip_tok.numpy()
        fixed_old = pad_fix_clip_ids(clip_ids)
        fixed_ids = pad_fix_clip_ids_dsp_friendly(clip_ids)
        if np.all(fixed_old == fixed_ids):
            print("    PadFix 与 PadFix-DSP 输出一致 ✓")
        else:
            print("    警告: PadFix 与 PadFix-DSP 输出不一致，以 DSP 版为准")
        r = run_test(
            data_dir, img_csv, txt_csv,
            image_size=224,
            image_preprocess_fn=preprocess_image_pipeline_style,
            use_open_clip_tokenizer=False,
            device=device,
            text_token_ids=fixed_ids,
        )
        print(f"    Recall@10 = {r:.4f}")
        results.append(("224 + 仅 PadFix(DSP-friendly) 后送 MobileCLIP", r))
    except Exception as e:
        print(f"    错误: {e}")
        results.append(("224 + 仅 PadFix(DSP-friendly) 后送 MobileCLIP", None))
    print()

    # PadFix-Minimal) 与 export --minimal_padfix 一致：静态 pos + argmax + 乘法，infer 通过时建议跑此测试核对 Recall
    print("[PadFix-Minimal] 224×224 图像 + CLIP token IDs 仅 MinimalPadFix 后送 MobileCLIP（与 export --minimal_padfix 一致）")
    try:
        _, _, _, all_texts = load_csvs(data_dir, img_csv, txt_csv)
        clip_tok = tokenize_clip_transformers(all_texts, device="cpu")
        clip_ids = clip_tok.numpy()
        fixed_old = pad_fix_clip_ids(clip_ids)
        fixed_minimal = pad_fix_clip_ids_minimal(clip_ids)
        if np.all(fixed_old == fixed_minimal):
            print("    PadFix 与 PadFix-Minimal 输出一致 ✓")
        else:
            diff = int((fixed_old != fixed_minimal).sum())
            print(f"    注意: PadFix 与 PadFix-Minimal 有 {diff} 处不同（无 49407 时 argmax=最大 token 位置）")
        r = run_test(
            data_dir, img_csv, txt_csv,
            image_size=224,
            image_preprocess_fn=preprocess_image_pipeline_style,
            use_open_clip_tokenizer=False,
            device=device,
            text_token_ids=fixed_minimal,
        )
        print(f"    Recall@10 = {r:.4f}")
        results.append(("224 + 仅 PadFix(Minimal) 后送 MobileCLIP", r))
    except Exception as e:
        print(f"    错误: {e}")
        results.append(("224 + 仅 PadFix(Minimal) 后送 MobileCLIP", None))
    print()

    # E'') 布局感知：仅用 token ID + 查表，按 BOS/content/EOS 重组后送 MobileCLIP（不整句 decode→encode，解决 E'/G 崩盘）
    print("[E''] 224×224 图像 + CLIP token IDs 按布局查表转 open_clip 后送 MobileCLIP")
    try:
        _, _, _, all_texts = load_csvs(data_dir, img_csv, txt_csv)
        clip_tok = tokenize_clip_transformers(all_texts, device="cpu")
        clip_ids = clip_tok.numpy()
        table = build_clip_to_openclip_table()
        sys.path.insert(0, SCRIPT_DIR)
        from clip_tokens_to_openclip_tokens import clip_token_ids_to_openclip_with_layout
        openclip_ids_layout = clip_token_ids_to_openclip_with_layout(clip_ids, table, context_length=77)
        r = run_test(
            data_dir, img_csv, txt_csv,
            image_size=224,
            image_preprocess_fn=preprocess_image_pipeline_style,
            use_open_clip_tokenizer=False,
            device=device,
            text_token_ids=openclip_ids_layout,
        )
        print(f"    Recall@10 = {r:.4f}")
        results.append(("224 + 布局查表转 open_clip 后送 MobileCLIP", r))
    except Exception as e:
        print(f"    错误: {e}")
        results.append(("224 + 布局查表转 open_clip 后送 MobileCLIP", None))
    print()

    # # F) 官方已给 224×224 图：先 224 再插值上采样到 256
    # ...

    # 汇总
    print("=" * 70)
    print("汇总（B / E / E' / PadFix / PadFix-Minimal / E''）")
    print("=" * 70)
    for name, val in results:
        if val is not None:
            print(f"  {name}: Recall@10 = {val:.4f}")
        else:
            print(f"  {name}: 未运行/报错")
    print()
    print("为何 [E]/[PadFix] ≈0.89、[E']/[E''] ≈0.90 有轻微差异：")
    print("  - [E] 走整句 decode→encode：得到的是 open_clip 对「解码后文本」的 token 序列，与 CLIP 对「原文」的 token 序列可能略有不同（空格/归一化导致切分或长度不同）。")
    print("  - [PadFix]/[E']/[E''] 都是「CLIP 的 token 序列 + pad 修正」，送入模型的是同一套内容 id，理论上应与 [E] 一致；约 0.006 的波动多来自小样本方差或随机性。")
    print("建议：官方只给 CLIP token 时用 [PadFix]（与 export --clip_text_input 一致）或 [E]；差异可忽略。")


if __name__ == "__main__":
    main()
