#!/usr/bin/env python3
"""
导出 MobileCLIP-S1（open_clip）的 image / text encoder 为 ONNX，严格对齐 LPCVC Track1 数据规范。

=== 赛事规定的 I/O 规范（必须遵守）===
Image:
  - 格式: RGB, float32, shape (1, 3, 224, 224)
  - 预处理: (1) resize 到 224x224, (2) 像素 /255 归一化到 [0,1], (3) HWC→CHW + batch 维
  - 不做 mean/std 归一化，模型输入即为 [0,1] 的 float32 (1,3,224,224)

Text:
  - 格式: int32, shape (1, 77)
  - Tokenizer: transformers.CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
  - add_special_tokens({'cls_token': tokenizer.eos_token})
  - padding='max_length', truncation=True, max_length=77 → input_ids (1, 77)

本脚本：image 输入 [0,1] float32 (1,3,224,224)；text 输入 int32 (1,77) CLIP token IDs。
--clip_text_input 时文本编码器仅做 PadFix（第一个 49407 后→0），与 openai-clip tokenizer 输出兼容。
输出到 exported_onnx_mobileclip/。依赖：pip install open-clip-torch transformers
"""
import sys
import os
import argparse
import numpy as np
import torch

# 若在 Sample_Solution 下运行且 open_clip 在仓库根目录，则加入路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import open_clip
except ImportError:
    print("请安装 open_clip: pip install open-clip-torch")
    sys.exit(1)

# --- 配置 ---
ONNX_DIR = "exported_onnx_mobileclip"
DEVICE = torch.device("cpu")
MODEL_NAME = "MobileCLIP-S1"
PRETRAINED = "datacompdr"
# MobileCLIP-S1 使用 mean=(0,0,0), std=(1,1,1)，这里我们按 224×224 导出，
# 与 QAI 评测要求以及 224 分辨率流水线保持一致。
IMAGE_SIZE = 224
CONTEXT_LENGTH = 77
# ------------


os.makedirs(ONNX_DIR, exist_ok=True)
print(f"ONNX 保存目录: {os.path.abspath(ONNX_DIR)}")
print(f"模型: {MODEL_NAME}, pretrained={PRETRAINED}")

# -----------------------------
# 1. 加载 MobileCLIP-S1
# -----------------------------
model_kwargs = {"image_mean": (0, 0, 0), "image_std": (1, 1, 1)}
out = open_clip.create_model_and_transforms(
    MODEL_NAME,
    pretrained=PRETRAINED,
    **model_kwargs
)


# 返回 (model, preprocess_train, preprocess_val)，取 out[0] 为 CLIP（即 REPL 里的 model[0]）
model = out[0] if isinstance(out, (tuple, list)) else out
model = model.to(DEVICE)
model = model.to(torch.float32)
model.eval()

from mobileclip.modules.common.mobileone import reparameterize_model

model = reparameterize_model(model)
# -----------------------------
# 2. Wrapper：图像编码器（输入 [0,1]，256×256）
# -----------------------------
class MobileCLIPImageEncoderWrapper(torch.nn.Module):
    """输入 [0,1] 图像，MobileCLIP-S1 不归一化，直接 visual(x)。"""
    def __init__(self, clip_model):
        super().__init__()
        self.visual = clip_model.visual

    def forward(self, images):
        return self.visual(images)


# -----------------------------
# 3. 文本编码器 Wrapper
# -----------------------------
class MobileCLIPTextEncoderWrapper(torch.nn.Module):
    """只包装 model.text；规范要求 text 输入 int32 (1,77)，内部转 int64 供 Embedding。"""
    def __init__(self, clip_model):
        super().__init__()
        self.text_module = clip_model.text

    def forward(self, token_ids):
        ids = token_ids.to(torch.int64) if token_ids.dtype != torch.int64 else token_ids
        return self.text_module(ids)


# CLIP 用 49407 同时表示 EOS 与 pad，open_clip 用 0 表示 pad。第一个 49407 视为 EOS，其后全部置 0。

class ClipPadFix(torch.nn.Module):
    """将每行第一个 EOS 之后的所有位置置 0。全程用 float 做 reduce，避免 ONNX 导出 INT32 ReduceMax（QNN HTP 不支持）。"""
    def __init__(self):
        super().__init__()
        self.register_buffer("eos_id", torch.tensor(49407, dtype=torch.long))
        self.register_buffer("pad_id", torch.tensor(0, dtype=torch.long))

    def forward(self, clip_token_ids):
        B, L = clip_token_ids.shape
        is_eos = (clip_token_ids == self.eos_id)
        # 用 float 的 min 求「第一个 EOS 的位置」，避免 argmax/reduce_max 导出 INT32
        pos_f = torch.arange(L, device=clip_token_ids.device, dtype=torch.float32).unsqueeze(0).expand(B, -1)
        scores = torch.where(is_eos, pos_f, torch.full_like(pos_f, L + 1.0))
        first_eos_idx_f = scores.min(dim=1)[0]
        has_eos = (first_eos_idx_f <= float(L))
        safe_eos_idx_f = torch.where(has_eos, first_eos_idx_f, torch.full_like(first_eos_idx_f, float(L)))
        safe_eos_idx = safe_eos_idx_f.clamp(max=float(L)).to(torch.int64)
        pos = torch.arange(L, device=clip_token_ids.device, dtype=torch.int64).unsqueeze(0)
        padding_mask = pos > safe_eos_idx.unsqueeze(1)
        return torch.where(padding_mask, self.pad_id, clip_token_ids)


class ClipPadFixDSPFriendly(torch.nn.Module):
    """
    专为高通 DSP/NPU 设计的 PadFix 模块（完美修正版）。
    彻底消灭动态索引、Where、Arange，全流程静态图矩阵运算，统一 Float32 避免隐式类型转换崩溃。
    """
    def __init__(self, context_length=77):
        super().__init__()
        self.register_buffer("eos_id", torch.tensor(49407.0, dtype=torch.float32))
        # 严格上三角 (diagonal=1)：W[i,j]=1 仅当 i<j，用于 MatMul 得到「当前位置左侧的 EOS 个数」
        W = torch.triu(torch.ones(context_length, context_length, dtype=torch.float32), diagonal=1)
        self.register_buffer("W_strict_upper", W)

    def forward(self, clip_token_ids):
        ids_f = clip_token_ids.to(torch.float32)
        is_eos_f = (ids_f == self.eos_id).to(torch.float32)
        eos_to_left = torch.matmul(is_eos_f, self.W_strict_upper)
        mask_f = (eos_to_left < 0.5).to(torch.float32)
        fixed_ids_f = ids_f * mask_f
        return fixed_ids_f.to(torch.int64)


class MinimalPadFix(torch.nn.Module):
    """
    极简 PadFix：静态 pos buffer + argmax(max 位置) + 乘法。DSP 若对 argmax 支持好可优先用此版。
    语义：保留 pos <= argmax(ids) 的位置。CLIP 中 49407(EOS) 为词表最大，故 argmax 即「第一个 EOS」；
    若序列中无 49407，则等于「最大 token 的位置」（与「第一个 EOS」略有差异，通常可接受）。
    """
    def __init__(self, context_length=77):
        super().__init__()
        self.register_buffer("pos", torch.arange(context_length, dtype=torch.int32).unsqueeze(0))

    def forward(self, token_ids):
        ids = token_ids.to(torch.int32)
        eos_index = ids.argmax(dim=-1, keepdim=True)
        mask = (self.pos <= eos_index).to(torch.int32)
        fixed_ids = ids * mask
        return fixed_ids.to(torch.int64)


class MobileCLIPTextEncoderWithClipInput(torch.nn.Module):
    """规范要求 text 输入 int32 (1,77)。接受 int32 后转 int64 再 PadFix + 文本编码，与 openai/clip-vit-base-patch32 输出兼容。"""
    def __init__(self, clip_model, dsp_friendly_padfix=True, minimal_padfix=False):
        super().__init__()
        if minimal_padfix:
            self.pad_fix = MinimalPadFix(context_length=CONTEXT_LENGTH)
            padfix_label = " [Minimal: static pos + argmax]"
        elif dsp_friendly_padfix:
            self.pad_fix = ClipPadFixDSPFriendly(context_length=CONTEXT_LENGTH)
            padfix_label = " [DSP-friendly: MatMul cumsum]"
        else:
            self.pad_fix = ClipPadFix()
            padfix_label = " [Legacy]"
        self.text_module = clip_model.text
        print("PadFix：CLIP token IDs (int32→int64) 经 pad 修正后送文本编码器。" + padfix_label)

    def forward(self, clip_token_ids):
        # 规范为 int32；DSP-friendly PadFix 内部会 to(int32)，再 to(int64) 输出；Legacy 需要 int64 输入
        ids = clip_token_ids.to(torch.int64) if clip_token_ids.dtype != torch.int64 else clip_token_ids
        fixed = self.pad_fix(ids)
        return self.text_module(fixed)


ap = argparse.ArgumentParser()
ap.add_argument("--clip_text_input", action="store_true", help="文本编码器接受 CLIP token IDs（仅 PadFix）")
ap.add_argument("--no_dsp_friendly_padfix", action="store_true", help="使用旧版 PadFix（Where/Arange/Min），易触发 DSP DMA 错误")
ap.add_argument("--minimal_padfix", action="store_true", help="使用 MinimalPadFix（静态 pos + argmax），DSP 对 argmax 友好时可试")
ap.add_argument("--simplify", action="store_true", help="使用 onnx-simplifier 简化模型（可选，需要 pip install onnx-simplifier）")
args = ap.parse_args()

image_encoder = MobileCLIPImageEncoderWrapper(model)
if args.clip_text_input:
    text_encoder = MobileCLIPTextEncoderWithClipInput(
        model,
        dsp_friendly_padfix=not args.no_dsp_friendly_padfix and not args.minimal_padfix,
        minimal_padfix=args.minimal_padfix,
    )
else:
    text_encoder = MobileCLIPTextEncoderWrapper(model)

# -----------------------------
# 4. 导出
# -----------------------------
image_encoder.eval()
text_encoder.eval()

# 与赛事规范一致：image float32 [0,1] (1,3,224,224)；text int32 (1,77)
dummy_image = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32, device=DEVICE)
dummy_text = torch.randint(0, 49408, (1, CONTEXT_LENGTH), dtype=torch.int32, device=DEVICE)

# 构建带标签的文件名
model_tag = MODEL_NAME.replace("-", "_").lower()  # MobileCLIP-S1 -> mobileclip_s1
image_size_tag = f"{IMAGE_SIZE}x{IMAGE_SIZE}"
text_input_tag = "clip_input" if args.clip_text_input else "openclip_input"

# Export Image Encoder（先导出原始文件）
image_filename = f"{model_tag}_image_{image_size_tag}.onnx"
image_onnx_path = os.path.join(ONNX_DIR, image_filename)
print(f"\n导出 Image Encoder -> {image_onnx_path} ...")
torch.onnx.export(
    image_encoder,
    dummy_image,
    image_onnx_path,
    input_names=["image"],
    output_names=["embedding"],
    opset_version=18,
    do_constant_folding=True,
    dynamic_axes=None,
    verbose=False,
    export_params=True,
    training=torch.onnx.TrainingMode.EVAL,
    dynamo=True,
)

# Export Text Encoder（先导出原始文件）
text_filename = f"{model_tag}_text_{text_input_tag}.onnx"
text_onnx_path = os.path.join(ONNX_DIR, text_filename)
print(f"导出 Text Encoder -> {text_onnx_path} ...")
torch.onnx.export(
    text_encoder,
    dummy_text,
    text_onnx_path,
    input_names=["text"],
    output_names=["text_embedding"],
    opset_version=18,
    do_constant_folding=True,
    dynamic_axes=None,
    verbose=False,
    export_params=True,
    training=torch.onnx.TrainingMode.EVAL,
    dynamo=True,
)

print("\nMobileCLIP-S1 ONNX 导出完成。")
if args.clip_text_input:
    print("文本编码器输入：CLIP token IDs（int32, 1x77），仅 PadFix。")
print("\n推理时文本预处理（与赛事一致）：")
print("  from transformers import CLIPTokenizer")
print("  tokenizer = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')")
print("  tokenizer.add_special_tokens({'cls_token': tokenizer.eos_token})")
print("  tokens = tokenizer(text, padding='max_length', truncation=True, max_length=77, return_tensors='pt')")
print("  text_input = tokens['input_ids'].numpy().astype(np.int32)  # shape (1, 77)")

# 可选的 ONNX 简化步骤（onnxsim 新 API：simplify(model) 返回 (model_simp, check)，需先 load 再 save）
if args.simplify:
    try:
        import onnx
        from onnxsim import simplify as onnx_simplify
        print("\n开始简化 ONNX 模型...")
        
        # 简化 Image Encoder
        print(f"简化 Image Encoder...")
        simplified_img_path = image_onnx_path.replace(".onnx", "_simplified.onnx")
        model_img = onnx.load(image_onnx_path)
        model_img_simp, check_img = onnx_simplify(model_img)
        if check_img:
            onnx.save(model_img_simp, simplified_img_path)
            print(f"  ✅ Image Encoder 简化完成: {os.path.basename(simplified_img_path)}")
        else:
            print(f"  ⚠️  Image Encoder 简化未通过校验，保留原始文件")
        
        # 简化 Text Encoder
        print(f"简化 Text Encoder...")
        simplified_txt_path = text_onnx_path.replace(".onnx", "_simplified.onnx")
        model_txt = onnx.load(text_onnx_path)
        model_txt_simp, check_txt = onnx_simplify(model_txt)
        if check_txt:
            onnx.save(model_txt_simp, simplified_txt_path)
            print(f"  ✅ Text Encoder 简化完成: {os.path.basename(simplified_txt_path)}")
        else:
            print(f"  ⚠️  Text Encoder 简化未通过校验，保留原始文件")
        
        if check_img or check_txt:
            print("\n✅ 简化后的模型已保存（文件名包含 '_simplified' 标签）。")
            print(f"📁 简化后的模型文件：")
            if check_img:
                print(f"   Image: {os.path.basename(simplified_img_path)}")
            if check_txt:
                print(f"   Text:  {os.path.basename(simplified_txt_path)}")
    except ImportError as e:
        print("\n⚠️  警告：未安装 onnx-simplifier 或 onnx，跳过简化步骤。")
        print("   如需使用，请运行: pip install onnx-simplifier onnx")
    except Exception as e:
        print(f"\n⚠️  简化过程出错: {e}")
        print("   原始模型已保存，可继续使用。")

# 打印最终的文件名信息
print(f"\n📁 导出的模型文件：")
print(f"   Image: {image_filename}")
print(f"   Text:  {text_filename}")
if args.simplify:
    print("\n💡 提交简化版：compile_and_profile_mobileclip 会按修改时间优先选中 *_simplified.onnx，提交前请在 QAI Hub 上跑通 profile 并核对 Recall。")
