#!/usr/bin/env python3
"""
从某次 run 的 summary + jsonl 中提取错误 case，按模型保存。
输出：图、GT、pred、sim score；共同错误；最佳模型错误。
"""
import os
import csv
import argparse
import json
from collections import defaultdict


def parse_args():
    p = argparse.ArgumentParser(description="提取检索错误 case：按模型 / 共同错误 / 最佳模型错误")
    p.add_argument("run_dir", type=str, nargs="?", default="runs/clip_siglip/20260208_030530",
                   help="本次 run 的目录，内含 summary.csv 与各模型 jsonl")
    p.add_argument("--out_dir", type=str, default=None,
                   help="错误结果输出目录，默认 run_dir/errors_by_model")
    return p.parse_args()


def load_summary(run_dir):
    path = os.path.join(run_dir, "summary.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            if not row.get("Model"):
                continue
            raw_recall = (row.get("Recall@10") or "").strip()
            try:
                recall_val = float(raw_recall) if raw_recall and raw_recall.upper() != "N/A" else 0.0
            except ValueError:
                recall_val = 0.0
            rows.append({
                "model": row["Model"].strip(),
                "recall": recall_val,
                "detail_file": row.get("Detail_File", "").strip(),
            })
    return rows


def resolve_jsonl_path(run_dir, detail_file):
    """Detail_File 可能是绝对或相对路径，统一到 run_dir 下文件名"""
    base = os.path.basename(detail_file)
    return os.path.join(run_dir, base)


def load_jsonl(path):
    if not os.path.isfile(path):
        return None
    results = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            results.append(json.loads(line))
    return results


def get_error_cases(results):
    """recall_at_k < 1.0 的样本"""
    return [r for r in results if r.get("recall_at_k", 1.0) < 1.0]


def row_for_error(rec):
    """一条错误记录 -> 用于 CSV 的字典：图, GT, recall, pred_1, sim_1, ..., pred_10, sim_10"""
    image = rec["image_name"]
    gt_texts = [g["text"] for g in rec["gt_texts"]]
    gt_str = " | ".join(gt_texts)
    recall = rec.get("recall_at_k", 0)
    row = {"图": image, "GT": gt_str, "recall": f"{recall:.4f}"}
    for i, p in enumerate(rec.get("retrieved_top_k", [])[:10], 1):
        row[f"pred_{i}"] = p.get("text", "")
        row[f"sim_{i}"] = f"{p.get('similarity', 0):.4f}"
        row[f"is_gt_{i}"] = "Y" if p.get("is_gt") else ""
    return row


def write_errors_csv(path, error_rows, fieldnames):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(error_rows)


def run_error_analysis(run_dir, out_dir=None, log_print=None):
    """
    对某次 run 统计 bad case：按模型错误、共同错误、最佳模型错误，写入 run_dir/errors_by_model/。
    可被 run_retrieval.py 在跑完后直接调用。
    log_print: 若提供则用其输出（如 run_retrieval 的 log_print），否则用 print。
    返回: (n_common_errors, out_dir) 或 (0, None) 若失败。
    """
    out = log_print if log_print else print
    run_dir = run_dir.rstrip("/")
    out_dir = out_dir or os.path.join(run_dir, "errors_by_model")
    os.makedirs(out_dir, exist_ok=True)

    try:
        summary = load_summary(run_dir)
    except FileNotFoundError:
        out("  [bad case] 未找到 summary.csv，跳过错误统计")
        return 0, None
    if not summary:
        out("  [bad case] summary.csv 无有效行，跳过")
        return 0, None

    best = max(summary, key=lambda x: x["recall"])
    best_name = best["model"]
    out(f"  Bad case 统计 -> {out_dir}")
    out(f"  最佳模型: {best_name} (Recall@10={best['recall']:.4f})")

    fieldnames = ["图", "GT", "recall"] + [f"pred_{i}" for i in range(1, 11)] + [f"sim_{i}" for i in range(1, 11)] + [f"is_gt_{i}" for i in range(1, 11)]

    errors_by_model = {}
    for s in summary:
        model_name = s["model"]
        jpath = resolve_jsonl_path(run_dir, s["detail_file"])
        results = load_jsonl(jpath)
        if results is None:
            continue
        errs = get_error_cases(results)
        errors_by_model[model_name] = {
            "error_images": set(r["image_name"] for r in errs),
            "error_rows": [row_for_error(r) for r in errs],
        }
        err_path = os.path.join(out_dir, f"{model_name}_errors.csv")
        write_errors_csv(err_path, errors_by_model[model_name]["error_rows"], fieldnames)
        out(f"    {model_name}: {len(errs)} 个错误")

    all_models = list(errors_by_model.keys())
    n_common = 0
    if all_models:
        common_images = errors_by_model[all_models[0]]["error_images"].copy()
        for m in all_models[1:]:
            common_images &= errors_by_model[m]["error_images"]
        best_rows_by_image = {r["图"]: r for r in errors_by_model.get(best_name, {}).get("error_rows", [])}
        common_rows = [best_rows_by_image[img] for img in common_images if img in best_rows_by_image]
        n_common = len(common_rows)
        if common_rows:
            write_errors_csv(os.path.join(out_dir, "common_errors_all_models.csv"), common_rows, fieldnames)
        out(f"    共同错误（所有模型都错）: {n_common} 张图 -> common_errors_all_models.csv")

    if best_name in errors_by_model:
        best_rows = errors_by_model[best_name]["error_rows"]
        write_errors_csv(os.path.join(out_dir, f"best_model_{best_name}_errors.csv"), best_rows, fieldnames)
        out(f"    最佳模型错误: {len(best_rows)} 张图 -> best_model_{best_name}_errors.csv")

    return n_common, out_dir


def main():
    args = parse_args()
    run_dir = args.run_dir.rstrip("/")
    out_dir = args.out_dir or os.path.join(run_dir, "errors_by_model")
    n_common, _ = run_error_analysis(run_dir, out_dir=out_dir, log_print=None)
    print()
    print("列说明: 图=图像名, GT=真实描述(多条用|分隔), recall=该图Recall, pred_i=第i名预测文本, sim_i=相似度, is_gt_i=是否命中GT")


if __name__ == "__main__":
    main()
