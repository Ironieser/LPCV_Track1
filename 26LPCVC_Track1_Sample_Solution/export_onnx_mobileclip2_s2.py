#!/usr/bin/env python3
"""
导出 MobileCLIP2-S2（open_clip）的 image / text encoder 为 ONNX，对齐 LPCVC Track1 数据规范。

MobileCLIP2-S2：timm fastvit_mci2，原生 image_size=256，预处理采用 MobileCLIP(v1) 风格的 0/1 归一化（_mccfg）。
为与赛事 224×224、输入 [0,1] 一致：force_image_size=224，image wrapper 直接接受 [0,1] 输入，不再额外做 mean/std。
Text：int32 (1,77) CLIP token IDs，MinimalPadFix 后送 model.text。

用法：
  python export_onnx_mobileclip2_s2.py --clip_text_input
  python export_onnx_mobileclip2_s2.py --clip_text_input --simplify
"""
import sys
import os
import argparse
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import open_clip
except ImportError:
    print("请安装 open_clip: pip install open-clip-torch")
    sys.exit(1)

# LPCVC Track1：224×224，[0,1]。MobileCLIP2-S2 使用 MobileCLIP 风格 0/1 归一化（无需 mean/std），force_image_size=224。
ONNX_DIR = "exported_onnx_mobileclip2_s2"
DEVICE = torch.device("cpu")
MODEL_NAME = "MobileCLIP2-S2"
PRETRAINED = "dfndr2b"
IMAGE_SIZE = 224
CONTEXT_LENGTH = 77

os.makedirs(ONNX_DIR, exist_ok=True)
print(f"ONNX 保存目录: {os.path.abspath(ONNX_DIR)}")
print(f"模型: {MODEL_NAME}, pretrained={PRETRAINED}")

# 加载 MobileCLIP2-S2；不覆盖 mean/std，让模型保持原生 0/1 归一化设定；force_image_size=224 与 LPCVC 规范一致
out = open_clip.create_model_and_transforms(
    MODEL_NAME,
    pretrained=PRETRAINED,
    force_image_size=IMAGE_SIZE,
)
model = out[0] if isinstance(out, (tuple, list)) else out
model = model.to(DEVICE)
model = model.to(torch.float32)
model.eval()


from mobileclip.modules.common.mobileone import reparameterize_model
model = reparameterize_model(model)

class MobileCLIP2S2ImageEncoderWrapper(torch.nn.Module):
    """输入 [0,1] 图像 (1,3,224,224)，直接送 visual，与 MobileCLIP v1/S1 的导出方式一致。"""
    def __init__(self, clip_model):
        super().__init__()
        self.visual = clip_model.visual

    def forward(self, images):
        return self.visual(images)


class MobileCLIP2S2TextEncoderWrapper(torch.nn.Module):
    """仅包装 model.text；输入 int32 (1,77)，转 int64 后直接送 text。"""
    def __init__(self, clip_model):
        super().__init__()
        self.text_module = clip_model.text

    def forward(self, token_ids):
        ids = token_ids.to(torch.int64) if token_ids.dtype != torch.int64 else token_ids
        return self.text_module(ids)


class MinimalPadFix(torch.nn.Module):
    """与 S1/S4 统一的 MinimalPadFix：静态 pos + argmax + 乘法。"""
    def __init__(self, context_length=77):
        super().__init__()
        self.register_buffer("pos", torch.arange(context_length, dtype=torch.int32).unsqueeze(0))

    def forward(self, token_ids):
        ids = token_ids.to(torch.int32)
        eos_index = ids.argmax(dim=-1, keepdim=True)
        mask = (self.pos <= eos_index).to(torch.int32)
        fixed_ids = ids * mask
        return fixed_ids.to(torch.int64)


class MobileCLIP2S2TextEncoderWithClipInput(torch.nn.Module):
    """Text 输入 int32 (1,77) CLIP token IDs -> MinimalPadFix -> text encoder。"""
    def __init__(self, clip_model):
        super().__init__()
        self.pad_fix = MinimalPadFix(context_length=CONTEXT_LENGTH)
        self.text_module = clip_model.text
        print("PadFix：CLIP token IDs (int32→int64) 经 MinimalPadFix 后送文本编码器。")

    def forward(self, clip_token_ids):
        ids = clip_token_ids.to(torch.int64) if clip_token_ids.dtype != torch.int64 else clip_token_ids
        fixed = self.pad_fix(ids)
        return self.text_module(fixed)


def main():
    ap = argparse.ArgumentParser(description="Export MobileCLIP2-S2 to ONNX")
    ap.add_argument("--clip_text_input", action="store_true", help="文本编码器接受 CLIP token IDs（PadFix）")
    ap.add_argument("--simplify", action="store_true", help="使用 onnx-simplifier 简化")
    args = ap.parse_args()

    image_encoder = MobileCLIP2S2ImageEncoderWrapper(model)
    if args.clip_text_input:
        text_encoder = MobileCLIP2S2TextEncoderWithClipInput(model)
    else:
        text_encoder = MobileCLIP2S2TextEncoderWrapper(model)

    image_encoder.eval()
    text_encoder.eval()

    dummy_image = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32, device=DEVICE)
    dummy_text = torch.randint(0, 49408, (1, CONTEXT_LENGTH), dtype=torch.int32, device=DEVICE)

    model_tag = "mobileclip2_s2"
    image_size_tag = f"{IMAGE_SIZE}x{IMAGE_SIZE}"
    text_input_tag = "clip_input" if args.clip_text_input else "openclip_input"

    image_filename = f"{model_tag}_image_{image_size_tag}.onnx"
    text_filename = f"{model_tag}_text_{text_input_tag}.onnx"
    image_onnx_path = os.path.join(ONNX_DIR, image_filename)
    text_onnx_path = os.path.join(ONNX_DIR, text_filename)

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

    print("\nMobileCLIP2-S2 ONNX 导出完成。")
    if args.clip_text_input:
        print("文本编码器输入：CLIP token IDs（int32, 1x77），MinimalPadFix。")
    print("图像：输入 [0,1] float32 (1,3,224,224)，不做额外 mean/std 归一化。")
    print("\n推理时文本预处理（与赛事一致）：")
    print("  tokenizer = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')")
    print("  tokenizer.add_special_tokens({'cls_token': tokenizer.eos_token})")
    print("  tokens = tokenizer(text, padding='max_length', truncation=True, max_length=77, return_tensors='pt')")
    print("  text_input = tokens['input_ids'].numpy().astype(np.int32)  # shape (1, 77)")
    print(f"\n📁 导出的模型文件：")
    print(f"   Image: {image_filename}")
    print(f"   Text:  {text_filename}")

    if args.simplify:
        try:
            import onnx
            from onnxsim import simplify as onnx_simplify
            print("\n开始简化 ONNX...")
            for name, path in [("Image", image_onnx_path), ("Text", text_onnx_path)]:
                out_path = path.replace(".onnx", "_simplified.onnx")
                m = onnx.load(path)
                m_simp, check = onnx_simplify(m)
                if check:
                    onnx.save(m_simp, out_path)
                    print(f"  ✅ {name}: {os.path.basename(out_path)}")
                else:
                    print(f"  ⚠️  {name} 简化未通过校验")
        except Exception as e:
            print(f"\n⚠️  简化出错: {e}")


if __name__ == "__main__":
    main()

