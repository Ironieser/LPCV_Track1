#!/usr/bin/env python3
"""
分析检索结果的示例脚本
展示如何使用 retrieval_utils 分析错误样本
"""
import argparse
from retrieval_utils import load_retrieval_results, analyze_errors


def main():
    parser = argparse.ArgumentParser(description="分析检索结果")
    parser.add_argument("result_file", type=str, help="检索结果文件 (.jsonl)")
    parser.add_argument("--output", type=str, default=None, help="错误分析输出文件")
    parser.add_argument("--show_samples", type=int, default=5, help="显示前N个错误样本")
    args = parser.parse_args()
    
    print(f"加载结果文件: {args.result_file}")
    results = load_retrieval_results(args.result_file)
    print(f"总样本数: {len(results)}")
    
    # 统计信息
    total_recall = sum(r["recall_at_k"] for r in results) / len(results)
    perfect_count = sum(1 for r in results if r["recall_at_k"] == 1.0)
    partial_count = sum(1 for r in results if 0 < r["recall_at_k"] < 1.0)
    fail_count = sum(1 for r in results if r["recall_at_k"] == 0.0)
    
    print(f"\n统计信息:")
    print(f"  平均 Recall@10: {total_recall:.4f}")
    print(f"  完全命中 (Recall=1.0): {perfect_count} ({perfect_count/len(results)*100:.1f}%)")
    print(f"  部分命中 (0<Recall<1.0): {partial_count} ({partial_count/len(results)*100:.1f}%)")
    print(f"  完全未中 (Recall=0.0): {fail_count} ({fail_count/len(results)*100:.1f}%)")
    
    # 分析错误
    print(f"\n分析错误样本...")
    errors = analyze_errors(args.result_file, args.output)
    print(f"错误样本数: {len(errors)}")
    
    if args.output:
        print(f"详细错误分析已保存到: {args.output}")
    
    # 显示部分错误样本
    if errors and args.show_samples > 0:
        print(f"\n前 {min(args.show_samples, len(errors))} 个错误样本:")
        print("="*80)
        
        for i, error in enumerate(errors[:args.show_samples], 1):
            print(f"\n[{i}] 图像: {error['image_name']}")
            print(f"    Recall: {error['recall']:.2f} (命中 {error['hit_count']}/{error['total_gt']})")
            
            print(f"\n    未命中的 GT:")
            for gt in error['missed_gt']:
                print(f"      - [{gt['text_num']}] {gt['text']}")
            
            print(f"\n    Top-3 检索结果:")
            for ret in error['top_3_retrieved']:
                marker = "✓" if ret['is_gt'] else " "
                print(f"      {marker} {ret['rank']}. [{ret['text_num']}] {ret['text'][:60]}... (相似度: {ret['similarity']:.3f})")
            print("-"*80)


if __name__ == "__main__":
    main()
