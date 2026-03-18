"""
检索结果保存工具
提供统一的结果保存接口，保存每张图像的详细检索结果
"""
import os
import json
import csv
from datetime import datetime


def save_retrieval_results(
    images_info,
    all_texts,
    all_text_nums,
    similarity_matrix,
    image_to_gt_indices,
    model_name,
    output_dir,
    k=10
):
    """
    保存详细的检索结果
    
    Args:
        images_info: list of (image_name, gt_text_nums)
        all_texts: list of all text strings
        all_text_nums: list of all text nums (对应 all_texts 的索引)
        similarity_matrix: (n_images, n_texts) numpy array
        image_to_gt_indices: list of set (GT 文本在 all_texts 中的索引)
        model_name: 模型名称
        output_dir: 输出目录
        k: top-k 结果数量
        
    Returns:
        result_file: 保存的结果文件路径
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建输出文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model_name = model_name.replace("/", "_").replace(" ", "_")
    result_file = os.path.join(output_dir, f"{safe_model_name}_{timestamp}.jsonl")
    
    n_images = similarity_matrix.shape[0]
    results = []
    
    for i in range(n_images):
        image_name, gt_nums = images_info[i]
        gt_indices = image_to_gt_indices[i]
        
        # 获取 top-k 检索结果
        sim_scores = similarity_matrix[i]
        topk_indices = sim_scores.argsort()[::-1][:k]  # 降序排列
        
        # 构建检索结果
        retrieved_results = []
        for rank, idx in enumerate(topk_indices, 1):
            text_num = all_text_nums[idx]
            text = all_texts[idx]
            score = float(sim_scores[idx])
            is_gt = idx in gt_indices
            
            retrieved_results.append({
                "rank": rank,
                "text_num": int(text_num),
                "text": text,
                "similarity": score,
                "is_gt": is_gt
            })
        
        # GT 信息
        gt_texts = []
        for text_num in gt_nums:
            if text_num in all_text_nums:
                idx = all_text_nums.index(text_num)
                gt_texts.append({
                    "text_num": int(text_num),
                    "text": all_texts[idx],
                    "in_topk": idx in set(topk_indices)
                })
            else:
                gt_texts.append({
                    "text_num": int(text_num),
                    "text": "NOT FOUND",
                    "in_topk": False
                })
        
        # 计算该图像的 recall
        total_gt = len(gt_indices)
        if total_gt > 0:
            hit_count = len(gt_indices & set(topk_indices))
            recall = hit_count / total_gt
        else:
            recall = 0.0
        
        # 保存该图像的结果
        result = {
            "image_name": image_name,
            "gt_text_nums": [int(x) for x in gt_nums],
            "gt_texts": gt_texts,
            "retrieved_top_k": retrieved_results,
            "recall_at_k": recall,
            "total_gt": total_gt,
            "hit_count": len(gt_indices & set(topk_indices)) if total_gt > 0 else 0
        }
        results.append(result)
    
    # 保存为 JSONL 格式（每行一个 JSON 对象，方便逐行读取大文件）
    with open(result_file, "w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
    
    return result_file


def save_summary_csv(all_model_results, output_file):
    """
    保存所有模型的汇总结果到 CSV
    
    Args:
        all_model_results: dict {model_name: {"recall": float, "result_file": str}}
        output_file: CSV 输出文件路径
    """
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Recall@10", "Detail_File"])
        for model_name, result in all_model_results.items():
            writer.writerow([
                model_name,
                f"{result['recall']:.4f}" if result.get('recall') is not None else "N/A",
                result.get('result_file', '')
            ])


def load_retrieval_results(result_file):
    """
    加载保存的检索结果
    
    Args:
        result_file: 结果文件路径
        
    Returns:
        list of dict: 检索结果列表
    """
    results = []
    with open(result_file, "r", encoding="utf-8") as f:
        for line in f:
            results.append(json.loads(line))
    return results


def analyze_errors(result_file, output_file=None):
    """
    分析检索错误，找出未命中的样本
    
    Args:
        result_file: 结果文件路径
        output_file: 错误分析输出文件（可选）
        
    Returns:
        list of dict: 错误样本列表
    """
    results = load_retrieval_results(result_file)
    errors = []
    
    for result in results:
        if result["recall_at_k"] < 1.0:  # 没有完全命中
            errors.append({
                "image_name": result["image_name"],
                "recall": result["recall_at_k"],
                "total_gt": result["total_gt"],
                "hit_count": result["hit_count"],
                "missed_gt": [gt for gt in result["gt_texts"] if not gt["in_topk"]],
                "top_3_retrieved": result["retrieved_top_k"][:3]
            })
    
    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(errors, f, ensure_ascii=False, indent=2)
    
    return errors
