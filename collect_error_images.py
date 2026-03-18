#!/usr/bin/env python3
"""
根据某模型的 errors CSV，把错误 case 对应的图片收集到指定文件夹，
并生成清单：每张图标出「答对的 GT」和「没答出来的 GT」，便于对比观察模型瓶颈。
"""
import os
import csv
import shutil
import argparse


def parse_args():
    p = argparse.ArgumentParser(description="收集错误 case 图片并标记答对/未答出 GT")
    p.add_argument("errors_csv", type=str, help="errors CSV 路径，如 .../CLIP-Base-32_errors.csv")
    p.add_argument("--image_dir", type=str, default="sample/images/default",
                   help="图片来源目录（相对项目根或绝对路径）")
    p.add_argument("--out_dir", type=str, default=None,
                   help="输出目录，默认在 errors_csv 同目录下建 <模型名>_error_images")
    p.add_argument("--project_root", type=str, default=None, help="项目根目录，用于解析相对路径")
    return p.parse_args()


def load_errors_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        fieldnames = r.fieldnames or []
        for row in r:
            if not row.get("图"):
                continue
            rows.append(row)
    return rows, fieldnames


def hit_and_miss(row):
    """从一行 errors CSV 解析：答对的 GT（top-10 里命中的）、没答出来的 GT。"""
    gt_raw = row.get("GT", "")
    gt_list = [t.strip() for t in gt_raw.split("|") if t.strip()]
    hit_set = set()
    for i in range(1, 11):
        if (row.get(f"is_gt_{i}") or "").strip().upper() == "Y":
            hit_set.add((row.get(f"pred_{i}") or "").strip())
    # 答对：GT 中在 top-10 里出现过的（按 pred 文本匹配）
    hit_gt = [g for g in gt_list if g in hit_set]
    # 没答出：GT 中没进 top-10 的
    miss_gt = [g for g in gt_list if g not in hit_set]
    return hit_gt, miss_gt


def main():
    args = parse_args()
    root = args.project_root or os.path.dirname(os.path.abspath(__file__))
    errors_csv = os.path.normpath(args.errors_csv)
    if not os.path.isabs(args.image_dir):
        image_dir = os.path.join(root, args.image_dir)
    else:
        image_dir = args.image_dir
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"图片来源目录不存在: {image_dir}")
    if not os.path.isfile(errors_csv):
        raise FileNotFoundError(f"errors CSV 不存在: {errors_csv}")

    # 输出目录：与 CSV 同目录，子文件夹 <模型名>_error_images
    base = os.path.basename(errors_csv)
    model_name = base.replace("_errors.csv", "").strip()
    parent = os.path.dirname(errors_csv)
    out_dir = args.out_dir or os.path.join(parent, f"{model_name}_error_images")
    os.makedirs(out_dir, exist_ok=True)

    rows, _ = load_errors_csv(errors_csv)
    if not rows:
        print("CSV 无有效行")
        return

    manifest = []
    for idx, row in enumerate(rows, 1):
        img_name = row.get("图", "").strip()
        if not img_name:
            continue
        src = os.path.join(image_dir, img_name)
        if not os.path.isfile(src):
            print(f"  跳过（图不存在）: {img_name}")
            continue
        hit_gt, miss_gt = hit_and_miss(row)
        recall = row.get("recall", "")
        # 复制图片，命名为 序号_原名，便于按顺序对比
        ext = os.path.splitext(img_name)[1]
        dest_name = f"{idx:02d}_{img_name}"
        dest = os.path.join(out_dir, dest_name)
        shutil.copy2(src, dest)
        manifest.append({
            "序号": idx,
            "图": img_name,
            "副本": dest_name,
            "recall": recall,
            "答对的GT": " | ".join(hit_gt) if hit_gt else "",
            "没答出的GT": " | ".join(miss_gt) if miss_gt else "",
        })

    # 写入 manifest.csv
    manifest_path = os.path.join(out_dir, "manifest.csv")
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["序号", "图", "副本", "recall", "答对的GT", "没答出的GT"])
        w.writeheader()
        w.writerows(manifest)

    # 写入简易 README 说明
    readme_path = os.path.join(out_dir, "README.txt")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(f"错误 case 图片汇总（模型: {model_name}）\n")
        f.write(f"来源: {errors_csv}\n")
        f.write(f"共 {len(manifest)} 张图，已按序号复制为 01_xxx.jpg, 02_xxx.jpg ...\n\n")
        f.write("manifest.csv 列说明:\n")
        f.write("  序号=错误序号  图=原名  recall=该图Recall  答对的GT=进 top-10 的 GT  没答出的GT=未进 top-10 的 GT\n\n")
        for m in manifest:
            f.write(f"--- {m['副本']} (recall={m['recall']}) ---\n")
            f.write(f"  答对: {m['答对的GT'] or '(无)'}\n")
            f.write(f"  未答出: {m['没答出的GT'] or '(无)'}\n\n")

    print(f"已收集 {len(manifest)} 张图片 -> {out_dir}")
    print(f"  manifest.csv : 答对/没答出 GT 清单")
    print(f"  README.txt   : 说明与逐条摘要")
    print(f"  图片命名     : 01_原名.jpg, 02_原名.jpg, ... 便于按序对比")


if __name__ == "__main__":
    main()
