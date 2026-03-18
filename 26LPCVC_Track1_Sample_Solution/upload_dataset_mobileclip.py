#!/usr/bin/env python3
"""
为 MobileCLIP-S1 pipeline 上传数据集：256×256 图像 + open_clip tokenizer。
与 upload_dataset.py 的差异：
- 图像：256×256（与 export_onnx_mobileclip / compile 一致），[0,1] 不归一化
- 文本：open_clip.get_tokenizer("MobileCLIP-S1")，与 run_mobileclip_retrieval 一致
使用方式：在 run_full_pipeline_mobileclip 中 Step 2 调用本脚本而非 upload_dataset.py
"""
import sys
import os
import csv
import numpy as np
import qai_hub
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import open_clip
except ImportError:
    print("请安装 open_clip: pip install open-clip-torch")
    sys.exit(1)

# MobileCLIP-S1：256×256，mean=(0,0,0) std=(1,1,1) 即输入 [0,1]
IMAGE_SIZE = 224
MODEL_NAME = "MobileCLIP-S1"

DATA_DIR = "/data/wangyang/sx/LPCV-Challenge-track1/sample"
IMG_CSV = "SampleDataset_Image_to_Textnums.csv"
TXT_CSV = "SampleDataset_Textnums_to_Texts.csv"
IMAGE_SUBFOLDER = "images/default"


def process_image(image_path, target_size=(224, 224)):
    """256×256，[0,1]，与 MobileCLIP 官方一致。"""
    image = Image.open(image_path).convert("RGB").resize(target_size)
    image_array = np.array(image, dtype=np.float32) / 255.0
    return np.transpose(image_array, (2, 0, 1))[np.newaxis, :]  # (1, C, H, W)


def load_images_strictly_by_csv(data_dir, img_csv_name, image_subfolder, target_size):
    csv_path = os.path.join(data_dir, img_csv_name)
    image_folder = os.path.join(data_dir, image_subfolder)
    ordered_images = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_name = row["Image_names"].strip()
            full_path = os.path.join(image_folder, img_name)
            if not os.path.exists(full_path):
                raise FileNotFoundError(f"Missing image: {img_name}")
            img_tensor = process_image(full_path, target_size=target_size)
            ordered_images.append(img_tensor)
    return ordered_images


def main():
    target_size = (IMAGE_SIZE, IMAGE_SIZE)
    print(f"MobileCLIP 数据集上传：图像 {IMAGE_SIZE}×{IMAGE_SIZE}，文本 tokenizer={MODEL_NAME}")
    print(f"数据目录: {DATA_DIR}")
    print()

    # 图像：按 CSV 顺序，256×256
    print(f"按 CSV 顺序加载图像 -> {target_size}")
    input_image = load_images_strictly_by_csv(DATA_DIR, IMG_CSV, IMAGE_SUBFOLDER, target_size)
    print(f"图像数量: {len(input_image)}, shape: {input_image[0].shape}")
    print(qai_hub.upload_dataset({"image": input_image}))
    print()

    # 文本：按 CSV 行顺序，open_clip tokenizer
    txt_csv_path = os.path.join(DATA_DIR, TXT_CSV)
    import pandas as pd
    df = pd.read_csv(txt_csv_path)
    prompts = df.iloc[:, 1].dropna().tolist()
    print(f"文本数量: {len(prompts)}（与 CSV 行序一致）")

    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    tokenized_texts = []
    for prompt in prompts:
        toks = tokenizer([prompt])  # (1, 77)
        tokenized_texts.append(toks.numpy().astype(np.int32))
    print(f"Token shape: {tokenized_texts[0].shape}, dtype: {tokenized_texts[0].dtype}")
    print(qai_hub.upload_dataset({"text": tokenized_texts}))
    print("✅ MobileCLIP 数据集上传完成")


if __name__ == "__main__":
    main()
