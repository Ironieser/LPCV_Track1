#!/usr/bin/env python3
"""
对比 HuggingFace CLIP tokenizer (openai/clip-vit-base-patch32) 与 open_clip tokenizer (MobileCLIP-S1)。
两者都基于 CLIP，本脚本检查：词表大小、特殊 token、同一句子的编码结果与序列布局是否一致。
"""
import sys
import os
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def main():
    from transformers import CLIPTokenizer as HFCLIPTokenizer
    import open_clip

    clip_name = "openai/clip-vit-base-patch32"
    openclip_name = "MobileCLIP-S1"
    context_length = 77

    print("=" * 70)
    print("CLIP vs open_clip Tokenizer 对比")
    print("=" * 70)

    # 1) 加载
    clip_tok = HFCLIPTokenizer.from_pretrained(clip_name)
    openclip_tok = open_clip.get_tokenizer(openclip_name)
    print(f"\n[1] 类型")
    print(f"  CLIP:      {type(clip_tok).__name__} ({clip_name})")
    print(f"  open_clip: {type(openclip_tok).__name__} ({openclip_name})")

    # 2) 词表大小
    clip_vocab = getattr(clip_tok, "vocab", None) or getattr(clip_tok, "encoder", None)
    if clip_vocab is not None:
        clip_vocab_size = len(clip_vocab)
    else:
        clip_vocab_size = getattr(clip_tok, "vocab_size", None) or len(clip_tok.get_vocab())
    print(f"\n[2] 词表大小")
    print(f"  CLIP:      {clip_vocab_size}")

    if hasattr(openclip_tok, "tokenizer"):
        # HFTokenizer 内部包装了 HF tokenizer
        inner = openclip_tok.tokenizer
        oc_vocab = getattr(inner, "vocab", None) or getattr(inner, "encoder", None)
        openclip_vocab_size = len(oc_vocab) if oc_vocab is not None else getattr(inner, "vocab_size", None)
    else:
        openclip_vocab_size = getattr(openclip_tok, "vocab_size", None)
        if openclip_vocab_size is None and hasattr(openclip_tok, "encoder"):
            openclip_vocab_size = len(openclip_tok.encoder)
    print(f"  open_clip: {openclip_vocab_size}")

    # 3) 特殊 token ID
    print(f"\n[3] 特殊 token ID")
    clip_bos = getattr(clip_tok, "bos_token_id", None)
    clip_eos = getattr(clip_tok, "eos_token_id", None)
    clip_pad = getattr(clip_tok, "pad_token_id", None)
    clip_unk = getattr(clip_tok, "unk_token_id", None)
    print(f"  CLIP:      bos={clip_bos}, eos={clip_eos}, pad={clip_pad}, unk={clip_unk}")

    if hasattr(openclip_tok, "tokenizer"):
        inner = openclip_tok.tokenizer
        oc_bos = getattr(inner, "bos_token_id", None)
        oc_eos = getattr(inner, "eos_token_id", None)
        oc_pad = getattr(inner, "pad_token_id", None)
        oc_cls = getattr(inner, "cls_token_id", None)
        print(f"  open_clip: bos={oc_bos}, eos={oc_eos}, pad={oc_pad}, cls={oc_cls}")
    else:
        oc_bos = getattr(openclip_tok, "sot_token_id", getattr(openclip_tok, "bos_token_id", None))
        oc_eos = getattr(openclip_tok, "eot_token_id", getattr(openclip_tok, "eos_token_id", None))
        print(f"  open_clip: sot(bos)={oc_bos}, eot(eos)={oc_eos} (SimpleTokenizer 无 pad/cls)")

    # 4) 同一批句子，两边编码后的序列布局
    sentences = [
        "a cat sitting on a mat",
        "A photo of a dog.",
        "hello world",
        "The quick brown fox jumps over the lazy dog.",
    ]
    print(f"\n[4] 同一句子编码后的序列布局 (context_length={context_length})")
    print("    CLIP 布局: 一般为 [BOS, t1, t2, ..., EOS, pad, pad, ...]")
    print("    open_clip 布局: 可能为 [BOS, t1, ..., EOS, pad, ..., cls] 或 [SOT, t1, ..., EOT, 0, ...]")

    for text in sentences:
        # CLIP (HF): 通常 max_length=77, 得到 [BOS, ..., EOS, pad...]
        clip_out = clip_tok(
            text,
            padding="max_length",
            max_length=context_length,
            truncation=True,
            return_tensors="np",
        )
        clip_ids = clip_out["input_ids"][0]

        # open_clip
        oc_out = openclip_tok([text], context_length=context_length)
        if hasattr(oc_out, "cpu"):
            oc_ids = oc_out.cpu().numpy()[0]
        else:
            oc_ids = np.array(oc_out[0])

        # 有效长度（到 EOS 或第一个 pad）
        def content_range(ids, eos_id, pad_id):
            end = len(ids)
            for i, x in enumerate(ids):
                if x == eos_id or x == pad_id:
                    end = i
                    break
            return end

        clip_end = content_range(clip_ids, clip_eos or 49407, clip_pad or 0)
        oc_eos_id = getattr(openclip_tok, "eot_token_id", None) or (getattr(openclip_tok.tokenizer, "eos_token_id", None) if hasattr(openclip_tok, "tokenizer") else None)
        oc_end = content_range(oc_ids, oc_eos_id or 49407, 0)

        print(f"\n  文本: \"{text[:50]}{'...' if len(text) > 50 else ''}\"")
        print(f"    CLIP:      len(有效)={clip_end}, [0]={clip_ids[0]}, [1:4]={clip_ids[1:4].tolist()}, ..., [{clip_end-1}]={clip_ids[clip_end-1]}, 最后={clip_ids[-3:]}")
        print(f"    open_clip: len(有效)={oc_end},   [0]={oc_ids[0]}, [1:4]={oc_ids[1:4].tolist()}, ..., [{oc_end-1}]={oc_ids[oc_end-1]}, 最后={oc_ids[-3:]}")

        # 内容区间是否一致：去掉 BOS/EOS 后的中间 token 数量
        clip_content = clip_ids[1:clip_end] if clip_end > 1 else []
        clip_content = [x for x in clip_content if x != (clip_eos or 49407)]
        oc_content = oc_ids[1:oc_end] if oc_end > 1 else []
        oc_content = [x for x in oc_content if x != (oc_eos_id or 49407)]
        same_content_ids = False
        if clip_content and oc_content and len(clip_content) == len(oc_content):
            same_content_ids = (np.array(clip_content) == np.array(oc_content)).all()
        print(f"    内容 token 数: CLIP={len(clip_content)}, open_clip={len(oc_content)}, 内容 ID 完全一致={same_content_ids}")

    # 5) 同一句子的「内容 token ID」逐位对比（看是否同源词表）
    print(f"\n[5] 内容 token ID 逐位对比（仅比较 BOS~EOS 之间的 id）")
    oe = getattr(openclip_tok, "eot_token_id", None) or (getattr(openclip_tok.tokenizer, "eos_token_id", None) if hasattr(openclip_tok, "tokenizer") else 49407)
    text = "a cat on a mat"
    clip_out = clip_tok(text, padding="max_length", max_length=context_length, truncation=True, return_tensors="np")
    clip_ids = clip_out["input_ids"][0]
    oc_out = openclip_tok([text], context_length=context_length)
    oc_ids = oc_out.cpu().numpy()[0] if hasattr(oc_out, "cpu") else np.array(oc_out[0])

    # 提取内容：CLIP 去掉首(BOS)尾(EOS 及之后)
    clip_bos_id = clip_bos if clip_bos is not None else 49406
    clip_eos_id = clip_eos if clip_eos is not None else 49407
    i = 1
    clip_content = []
    while i < len(clip_ids) and clip_ids[i] != clip_eos_id and clip_ids[i] != (clip_pad or 0):
        clip_content.append(clip_ids[i])
        i += 1
    j = 1
    oc_content = []
    while j < len(oc_ids) and oc_ids[j] != oe and oc_ids[j] != 0:
        oc_content.append(oc_ids[j])
        j += 1

    print(f"  句子: \"{text}\"")
    print(f"  CLIP 内容 IDs:      {clip_content}")
    print(f"  open_clip 内容 IDs: {oc_content}")
    if len(clip_content) == len(oc_content):
        diff = sum(1 for a, b in zip(clip_content, oc_content) if a != b)
        print(f"  逐位相同数: {len(clip_content) - diff}/{len(clip_content)}, 不同数: {diff}")
    else:
        print(f"  长度不同，无法逐位比较")

    # 6) 解码对比：同一 id 在两边解码是否同一字符串
    print(f"\n[6] 同一 token ID 在两边的解码（采样若干 id）")
    for tid in [0, 49406, 49407, 2368, 271, 1629, 257, 2204]:  # 0, BOS, EOS, 以及 "a cat on" 可能出现的 id
        try:
            clip_dec = clip_tok.decode([tid], skip_special_tokens=False)
        except Exception:
            clip_dec = "<err>"
        if hasattr(openclip_tok, "decoder") and isinstance(getattr(openclip_tok, "decoder"), dict):
            try:
                oc_dec = openclip_tok.decoder.get(int(tid), "<unk>")
            except Exception:
                oc_dec = "<err>"
        elif hasattr(openclip_tok, "tokenizer"):
            try:
                oc_dec = openclip_tok.tokenizer.decode([tid], skip_special_tokens=False)
            except Exception:
                oc_dec = "<err>"
        else:
            oc_dec = "N/A"
        print(f"  id={tid}: CLIP decode=\"{str(clip_dec)[:50]}\" | open_clip decode=\"{str(oc_dec)[:50]}\"")

    # 7) 结论
    print("\n" + "=" * 70)
    print("结论")
    print("=" * 70)
    print("  - 若 BOS/EOS/pad 一致且内容 token ID 完全一致 → 词表与布局可能一致，差异主要在「是否末尾 cls」。")
    print("  - 若内容 ID 不一致 → 两边词表或 BPE 不同，不能简单按位置映射，必须整句 decode→encode 或布局查表。")
    print("  - 若 open_clip 最后一格是 cls(101 等) 而 CLIP 是 pad(0) → 序列布局不同，逐位置映射会错位。")


if __name__ == "__main__":
    main()
