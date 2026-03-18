#!/usr/bin/env python3
"""
官方流程只提供 CLIP tokenizer 处理后的文本时，将 CLIP token IDs 转为 open_clip (MobileCLIP) token IDs。

用法：
- 若你在「上传/预处理」阶段能拿到原始文本：直接用 open_clip tokenizer 上传（upload_dataset_mobileclip.py）。
- 若你只能拿到 CLIP token IDs（例如官方接口只给 CLIP 编码）：
  1. 用本脚本把 CLIP token IDs 解码成文本，再用 open_clip 编码，得到可喂给 MobileCLIP 的 token IDs；
  2. 或在能控制输入的地方先跑一遍本转换，再把转换后的 ID 送给 MobileCLIP 文本编码器。

依赖：transformers (CLIP), open_clip
"""
import sys
import os
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

CLIP_TOKENIZER_NAME = "openai/clip-vit-base-patch32"
OPENCLIP_MODEL_NAME = "MobileCLIP-S1"


def get_clip_tokenizer():
    from transformers import CLIPTokenizer
    return CLIPTokenizer.from_pretrained(CLIP_TOKENIZER_NAME)


def get_openclip_tokenizer():
    import open_clip
    return open_clip.get_tokenizer(OPENCLIP_MODEL_NAME)


def clip_token_ids_to_text(clip_token_ids, clip_tokenizer=None):
    """
    CLIP token IDs (batch, 77) 或 (77,) -> 解码为文本列表。
    会去掉 padding，只保留有效 token。
    """
    if clip_tokenizer is None:
        clip_tokenizer = get_clip_tokenizer()
    clip_token_ids = np.asarray(clip_token_ids)
    if clip_token_ids.ndim == 1:
        clip_token_ids = clip_token_ids[np.newaxis, :]
    texts = []
    for row in clip_token_ids:
        # 去掉 padding (0) 和 EOS 之后的；decode 会处理
        ids = torch.tensor(row, dtype=torch.long)
        t = clip_tokenizer.decode(ids, skip_special_tokens=True)
        texts.append(t.strip())
    return texts


def text_to_openclip_token_ids(texts, openclip_tokenizer=None, context_length=77):
    """文本列表 -> open_clip token IDs (N, 77), int64 numpy."""
    if openclip_tokenizer is None:
        openclip_tokenizer = get_openclip_tokenizer()
    toks = openclip_tokenizer(texts, context_length=context_length)
    if isinstance(toks, torch.Tensor):
        return toks.cpu().numpy().astype(np.int64)
    return np.array(toks, dtype=np.int64)


def clip_token_ids_to_openclip_token_ids(clip_token_ids, context_length=77):
    """
    CLIP token IDs -> 文本 -> open_clip token IDs。
    clip_token_ids: (N, 77) 或 (77,) numpy/list，dtype 任意可转 int。
    returns: (N, 77) int64 numpy，可直接喂给 MobileCLIP 文本编码器。
    """
    clip_token_ids = np.asarray(clip_token_ids, dtype=np.int64)
    if clip_token_ids.ndim == 1:
        clip_token_ids = clip_token_ids[np.newaxis, :]
    clip_tok = get_clip_tokenizer()
    openclip_tok = get_openclip_tokenizer()
    texts = clip_token_ids_to_text(clip_token_ids, clip_tok)
    return text_to_openclip_token_ids(texts, openclip_tok, context_length)


# CLIP (HuggingFace openai/clip-vit-base-patch32) 特殊 token id
CLIP_BOS_ID = 49406
CLIP_EOS_ID = 49407
CLIP_PAD_ID = 0


def _get_openclip_special_ids(openclip_tokenizer=None, context_length=77):
    """通过 tokenize 空串和短句推断 open_clip 的 BOS/EOS/pad/cls（若有）。"""
    if openclip_tokenizer is None:
        openclip_tokenizer = get_openclip_tokenizer()
    toks_empty = openclip_tokenizer([""], context_length=context_length)
    if isinstance(toks_empty, torch.Tensor):
        toks_empty = toks_empty.cpu().numpy()
    row = np.asarray(toks_empty[0])
    openclip_bos = int(row[0])
    openclip_eos = int(row[1]) if row[1] != 0 else int(row[0])
    openclip_pad = 0
    # 若最后一格非 0 且与 BOS/EOS 不同，多为 cls（HFTokenizer 的 _pad_and_add_class_token）
    last = int(row[-1])
    openclip_cls = last if (last != 0 and last != openclip_bos and last != openclip_eos) else None
    return openclip_bos, openclip_eos, openclip_pad, openclip_cls


def clip_token_ids_to_openclip_with_layout(clip_token_ids, table, context_length=77, openclip_tokenizer=None):
    """
    仅用 token ID + 查表，按布局重组：从 CLIP 序列中取出 BOS/EOS 之间的内容，用 table 映射后，
    按 open_clip 的 [BOS, content, EOS, pad..., cls] 重组。不依赖整句 decode/encode，可复现 [E] 效果。
    clip_token_ids: (N, L) int64
    table: (CLIP_VOCAB_SIZE,) 即 build_clip_to_openclip_table() 的返回值
    returns: (N, context_length) int64
    """
    clip_token_ids = np.asarray(clip_token_ids, dtype=np.int64)
    if clip_token_ids.ndim == 1:
        clip_token_ids = clip_token_ids[np.newaxis, :]
    L = clip_token_ids.shape[1]
    if context_length is None:
        context_length = L
    table = np.asarray(table, dtype=np.int64)
    openclip_bos, openclip_eos, openclip_pad, openclip_cls = _get_openclip_special_ids(
        openclip_tokenizer, context_length
    )

    out = np.full((clip_token_ids.shape[0], context_length), openclip_pad, dtype=np.int64)
    for b in range(clip_token_ids.shape[0]):
        row = clip_token_ids[b]
        # CLIP 布局: [BOS, c1, c2, ..., EOS, pad, ...]
        pos = 1 if (L > 0 and row[0] == CLIP_BOS_ID) else 0
        content_end = L
        for i in range(pos, L):
            if row[i] == CLIP_EOS_ID or row[i] == CLIP_PAD_ID:
                content_end = i
                break
        content = row[pos:content_end]
        content = content[(content != CLIP_EOS_ID) & (content != CLIP_PAD_ID)]
        content_mapped = table[np.clip(content, 0, len(table) - 1)]
        n_content = len(content_mapped)
        # open_clip: [BOS, content..., EOS, pad..., (cls)]
        out[b, 0] = openclip_bos
        if n_content > 0:
            out[b, 1 : 1 + n_content] = content_mapped
        out[b, 1 + n_content] = openclip_eos
        if openclip_cls is not None:
            if 2 + n_content < context_length - 1:
                out[b, 2 + n_content : context_length - 1] = openclip_pad
            out[b, -1] = openclip_cls
        else:
            if 2 + n_content < context_length:
                out[b, 2 + n_content :] = openclip_pad
    return out


if __name__ == "__main__":
    # 示例：本地有一段用 CLIP 编码的 token IDs，转成 open_clip 的
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--clip_tokens_npy", type=str, default="", help=".npy 文件，shape (N, 77) CLIP token IDs")
    p.add_argument("--out_npy", type=str, default="", help="输出 .npy，open_clip token IDs")
    args = p.parse_args()

    if args.clip_tokens_npy and args.out_npy:
        arr = np.load(args.clip_tokens_npy)
        out = clip_token_ids_to_openclip_token_ids(arr)
        np.save(args.out_npy, out)
        print(f"Converted {arr.shape} -> {out.shape}, saved to {args.out_npy}")
    else:
        print("Usage: python clip_tokens_to_openclip_tokens.py --clip_tokens_npy <path> --out_npy <path>")
        print("Or import: from clip_tokens_to_openclip_tokens import clip_token_ids_to_openclip_token_ids")
