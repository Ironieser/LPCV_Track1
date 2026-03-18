#!/usr/bin/env python3
"""
用命令行传入的 compiled_id / dataset_id 跑推理与评估，供 run_full_pipeline 调用。
不修改 inference.py；逻辑与 inference.py 一致，仅 tasks 由参数提供。
"""
import argparse
import numpy as np
import pandas as pd
import qai_hub
from sklearn.metrics.pairwise import cosine_similarity


def run_inference(model, device, input_dataset, name=None, force_npu_only=False):
    """
    force_npu_only: 若模型是用 compile_and_profile_mobileclip.py --force_npu 编译的，此处也应传 True，避免 DSP 执行。
    """
    opts = "--max_profiler_iterations 1"
    if force_npu_only:
        opts += " --compute_unit npu"
    inference_job = qai_hub.submit_inference_job(
        model=model,
        device=device,
        inputs=input_dataset,
        options=opts,
        name=name  # 可选：为 inference job 设置一个描述性名字
    )
    inference_job.wait()
    return inference_job.job_id


def parse_ground_truth(txt_list, img_list):
    df_img = pd.read_csv(img_list)
    df_txt = pd.read_csv(txt_list)
    txt_id = df_txt.iloc[:, 0].dropna().astype(np.int16).tolist()
    gt = df_img.iloc[:, 1].dropna().tolist()
    return txt_id, gt


def evaluate_track1(img_output, txt_output, txt_list, img_list, k=10):
    img_embeds = np.vstack([x for x in img_output])
    txt_embeds = np.vstack([x for x in txt_output])
    img_embeds = img_embeds / np.linalg.norm(img_embeds, axis=1, keepdims=True)
    txt_embeds = txt_embeds / np.linalg.norm(txt_embeds, axis=1, keepdims=True)
    sim_matrix = cosine_similarity(img_embeds, txt_embeds)
    txt_id, gt = parse_ground_truth(txt_list, img_list)
    recalls = []
    for i in range(len(img_embeds)):
        gt_ids = [int(x) for x in gt[i].split(";")]
        top_k = np.argsort(-sim_matrix[i])[:k]
        predicted_txt_ids = [txt_id[idx] for idx in top_k]
        matched = len(set(predicted_txt_ids) & set(gt_ids))
        recalls.append(matched / len(gt_ids))
    return np.mean(recalls)


# 上传一次后 dataset ID 固定，后续 inference 可省略
DEFAULT_IMAGE_DATASET_ID = "d7l05nzr7"
DEFAULT_TEXT_DATASET_ID = "d9vpg5o59"

# 填 Compile Job ID（last_compile_ids_mobileclip.txt 里的两行），不是 Model ID；提交表单与本地 inference 都用 Job ID
DEFAULT_IMAGE_COMPILED_ID = "j57d106q5"
DEFAULT_TEXT_COMPILED_ID = "jp4w6k8qg"


def main():
    p = argparse.ArgumentParser(description="Run inference with IDs from pipeline.")
    p.add_argument("--image_compiled_id", type=str, default=DEFAULT_IMAGE_COMPILED_ID)
    p.add_argument("--text_compiled_id", type=str, default=DEFAULT_TEXT_COMPILED_ID)
    p.add_argument("--image_dataset_id", type=str, default=DEFAULT_IMAGE_DATASET_ID,
                   help=f"默认 {DEFAULT_IMAGE_DATASET_ID}（upload_dataset 后不变）")
    p.add_argument("--text_dataset_id", type=str, default=DEFAULT_TEXT_DATASET_ID,
                   help=f"默认 {DEFAULT_TEXT_DATASET_ID}（upload_dataset 后不变）")
    p.add_argument(
        "--sample_dir",
        type=str,
        default="/data/wangyang/sx/LPCV-Challenge-track1/sample",
        help="Sample 目录，含 Textnums_to_Texts 与 Image_to_Textnums CSV",
    )
    p.add_argument("--force_npu", action="store_true",
                    help="推理使用 --compute_unit npu，与编译时 --force_npu 对应，避免 QnnDsp DMA 错误")
    args = p.parse_args()

    device = qai_hub.Device("XR2 Gen 2 (Proxy)")
    tasks = {
        "text": {"compiled_id": args.text_compiled_id, "dataset_id": args.text_dataset_id},
        "image": {"compiled_id": args.image_compiled_id, "dataset_id": args.image_dataset_id},
    }

    outputs = {}
    for task_name, info in tasks.items():
        compiled_id = info["compiled_id"]
        input_dataset = qai_hub.get_dataset(info["dataset_id"])
        job = qai_hub.get_job(compiled_id)
        compiled_model = job.get_target_model()

        print(f"Running inference for {task_name} model {compiled_model.model_id} on device {device.name}")
        if args.force_npu:
            print("  (使用 --compute_unit npu)")
        inference_name = f"MobileCLIP-S1_{task_name.capitalize()}Encoder_Inference"
        inference_id = run_inference(compiled_model, device, input_dataset, name=inference_name, force_npu_only=args.force_npu)
        inference_job = qai_hub.get_job(inference_id)

        if inference_job.get_status().failure:
            print(f"{task_name.capitalize()} inference failed")
            outputs[task_name] = None
        else:
            inference_output = inference_job.download_output_data()
            outputs[task_name] = inference_output["output_0"]

    result = evaluate_track1(
        outputs["image"],
        outputs["text"],
        f"{args.sample_dir}/SampleDataset_Textnums_to_Texts.csv",
        f"{args.sample_dir}/SampleDataset_Image_to_Textnums.csv",
    )
    print(result)
    return result


if __name__ == "__main__":
    main()
