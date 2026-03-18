#!/usr/bin/env python3
"""
对比 MobileCLIP-S1 与 CLIP-Base-32 的 jsonl 结果：
- MobileCLIP 多答对了哪些（图+GT）
- CLIP 多答对了哪些
- MobileCLIP 性能更高的原因（哪些数据答对了）
"""
import json
import argparse
from collections import defaultdict


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def get_gt_hits(rows):
    """返回: { image_name: { text_num: (text, in_topk) } }"""
    out = {}
    for r in rows:
        name = r["image_name"]
        out[name] = {}
        for gt in r["gt_texts"]:
            num = gt["text_num"]
            text = gt["text"]
            in_topk = gt["in_topk"]
            out[name][num] = (text, in_topk)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mobileclip", default="runs/mobileclip/20260208_053839/MobileCLIP-S1_20260208_053849.jsonl")
    p.add_argument("--clip", default="runs/clip_siglip/20260208_034841/CLIP-Base-32_20260208_034852.jsonl")
    args = p.parse_args()

    mc_rows = load_jsonl(args.mobileclip)
    clip_rows = load_jsonl(args.clip)

    mc_hits = get_gt_hits(mc_rows)
    clip_hits = get_gt_hits(clip_rows)

    # 按 image 汇总 recall
    mc_recalls = {r["image_name"]: r["recall_at_k"] for r in mc_rows}
    clip_recalls = {r["image_name"]: r["recall_at_k"] for r in clip_rows}

    all_images = sorted(set(mc_hits.keys()) | set(clip_hits.keys()))

    mobileclip_only = []   # (image, text_num, text) 仅 MobileCLIP 答对
    clip_only = []         # (image, text_num, text) 仅 CLIP 答对

    for name in all_images:
        mc_g = mc_hits.get(name, {})
        clip_g = clip_hits.get(name, {})
        all_nums = set(mc_g.keys()) | set(clip_g.keys())
        for num in all_nums:
            mc_text, mc_ok = mc_g.get(num, (None, False))
            clip_text, clip_ok = clip_g.get(num, (None, False))
            text = mc_text or clip_text
            if mc_ok and not clip_ok:
                mobileclip_only.append((name, num, text))
            elif clip_ok and not mc_ok:
                clip_only.append((name, num, text))

    # 汇总 recall
    mc_mean = sum(mc_recalls.values()) / len(mc_recalls) if mc_recalls else 0
    clip_mean = sum(clip_recalls.values()) / len(clip_recalls) if clip_recalls else 0

    print("=" * 70)
    print("MobileCLIP-S1 vs CLIP-Base-32 对比")
    print("=" * 70)
    print(f"平均 Recall@10  MobileCLIP: {mc_mean:.4f}  CLIP: {clip_mean:.4f}")
    print()

    print("=" * 70)
    print("【MobileCLIP 多答对的】即 MobileCLIP in_topk=True 且 CLIP in_topk=False")
    print("=" * 70)
    for name, num, text in mobileclip_only:
        print(f"  {name}")
        print(f"    text_num={num}: {text!r}")
    print(f"共 {len(mobileclip_only)} 条")
    print()

    print("=" * 70)
    print("【CLIP 多答对的】即 CLIP in_topk=True 且 MobileCLIP in_topk=False")
    print("=" * 70)
    for name, num, text in clip_only:
        print(f"  {name}")
        print(f"    text_num={num}: {text!r}")
    print(f"共 {len(clip_only)} 条")
    print()

    # 按图分组展示：哪些图 MobileCLIP recall 更高
    print("=" * 70)
    print("【MobileCLIP recall 更高的图】")
    print("=" * 70)
    for name in all_images:
        mr = mc_recalls.get(name, 0)
        cr = clip_recalls.get(name, 0)
        if mr > cr:
            diff = len([x for x in mobileclip_only if x[0] == name]) - len([x for x in clip_only if x[0] == name])
            print(f"  {name}: MobileCLIP={mr:.4f}  CLIP={cr:.4f}  (多答对 {diff} 条)")
    print()

    print("=" * 70)
    print("【CLIP recall 更高的图】")
    print("=" * 70)
    for name in all_images:
        mr = mc_recalls.get(name, 0)
        cr = clip_recalls.get(name, 0)
        if cr > mr:
            diff = len([x for x in clip_only if x[0] == name]) - len([x for x in mobileclip_only if x[0] == name])
            print(f"  {name}: CLIP={cr:.4f}  MobileCLIP={mr:.4f}  (多答对 {diff} 条)")
    print()

    # 简要总结：MobileCLIP 性能更高的原因
    print("=" * 70)
    print("【结论】MobileCLIP 性能更高的原因（多答对的数据）")
    print("=" * 70)
    print("MobileCLIP 多答对 {} 条，CLIP 多答对 {} 条；净多 {} 条。".format(
        len(mobileclip_only), len(clip_only), len(mobileclip_only) - len(clip_only)))
    if mobileclip_only:
        by_image = defaultdict(list)
        for name, num, text in mobileclip_only:
            by_image[name].append((num, text))
        print("\n按图汇总 - MobileCLIP 多答对的 GT：")
        for name in sorted(by_image.keys()):
            print(f"\n  {name}:")
            for num, text in by_image[name]:
                print(f"    - {text!r}")


if __name__ == "__main__":
    main()
