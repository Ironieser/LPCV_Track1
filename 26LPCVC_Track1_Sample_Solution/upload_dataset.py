import pandas as pd
from transformers import CLIPTokenizer
import torch
import numpy as np
import os
import qai_hub
from PIL import Image
import csv

def process_image(image_path, target_size=(224, 224)):
    """Loads and processes an image to the required input shape (C, H, W)."""
    image = Image.open(image_path).convert('RGB').resize(target_size)
    image_array = np.array(image, dtype=np.float32) / 255.0  # Normalize
    return np.transpose(image_array, (2, 0, 1))[np.newaxis, :]  # Convert to (1, C, H, W)

def load_images_from_folder(folder_path, target_size=(224, 224)):
    """Loads and processes all images in a folder, sorted by name."""
    image_paths = sorted([
        os.path.join(folder_path, f) for f in os.listdir(folder_path)
        if f.lower().endswith(('.jpg', '.png', '.jpeg', '.webp'))
    ])
    return [process_image(path, target_size) for path in image_paths]


def load_images_strictly_by_csv(data_dir, img_csv_name, image_subfolder=""):
    """
    完全依照 CSV 的行顺序加载图片。
    这样 AI Hub 返回的第 i 个结果，就一定对应 CSV 第 i 行的 GT。
    """
    csv_path = os.path.join(data_dir, img_csv_name)
    image_folder = os.path.join(data_dir, image_subfolder)
    
    ordered_images = []
    
    print(f"Reading image order from CSV: {csv_path}")
    
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            # 1. 从 CSV 拿到文件名
            img_name = row["Image_names"].strip()
            full_path = os.path.join(image_folder, img_name)
            
            # 2. 加载图片
            if os.path.exists(full_path):
                img_tensor = process_image(full_path)
                ordered_images.append(img_tensor)
            else:
                print(f"Error: Image in CSV not found on disk: {img_name}")
                # 如果缺少图片，必须报错或补一个全0 tensor，
                # 绝对不能跳过，否则后面的顺序全乱了！
                raise FileNotFoundError(f"Missing image: {img_name}")
                
    return ordered_images

# 数据集根目录和 CSV 文件
data_dir = "/data/wangyang/sx/LPCV-Challenge-track1/sample"
img_csv_name = "SampleDataset_Image_to_Textnums.csv"
image_subfolder = "images/default"

# Process images - 必须按 CSV 顺序加载！
print(f"Loading images in CSV order from {data_dir}/{image_subfolder}")
input_image = load_images_strictly_by_csv(data_dir, img_csv_name, image_subfolder)
print(f"Total images loaded: {len(input_image)}")

# Check dataset properties
print(f"First image shape: {input_image[0].shape}")  # Should be (1, 3, 224, 224)
print(f"✅ 图像已按 CSV 行顺序加载，确保与 GT 对齐")
print()

# Upload dataset
print(qai_hub.upload_dataset({"image": input_image}))

# Load text CSV - 也必须按 CSV 顺序！
txt_csv_path = "/data/wangyang/sx/LPCV-Challenge-track1/sample/SampleDataset_Textnums_to_Texts.csv"
print(f"Loading texts in CSV order from {txt_csv_path}")
df = pd.read_csv(txt_csv_path)

# Get unique text prompts in order from the second column, drop NaN
# 注意：这里的顺序必须与 Text_nums 的顺序一致
prompts = df.iloc[:, 1].dropna().tolist()
print(f"Total texts loaded: {len(prompts)}")
print(f"✅ 文本已按 CSV 行顺序加载（Text_nums 0 -> {len(prompts)-1}）")
print()

# Load CLIP tokenizer
tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")

# Tokenize prompts into numpy arrays of shape (1, 77) and dtype int32
tokenized_texts = []
for prompt in prompts:
    tokens = tokenizer(
        prompt,
        padding="max_length",
        truncation=True,
        max_length=77,
        return_tensors="pt"
    )["input_ids"].to(torch.int32)  # torch tensor [1, 77], int32
    tokenized_texts.append(tokens.numpy())  # convert to numpy array

# Example: check first element
print(tokenized_texts[0].shape)  # (1, 77)
print(tokenized_texts[0].dtype)  # int32

print(qai_hub.upload_dataset({"text": tokenized_texts}))