#!/usr/bin/env python3
"""
导出 LPCV Layer Imitation（层融合）训练得到的 MobileCLIP-S1 为 ONNX。
仅 image encoder 做层融合：compress_model + checkpoint；text encoder 不做 merge，为 LPCV 预训练原始 text。
使用 LPCV2025_Track1_Winning_Solution 的 mobileclip + compress_model，加载自定义 checkpoint（如 output/40_469.pt）。
I/O 与赛事规范一致：image float32 (1,3,224,224) [0,1]，text int32 (1,77) CLIP token。
文本侧 PadFix 与 export_onnx_mobileclip 一致，使用 DSP-friendly 实现（MatMul 严格上三角）。

用法（在 26LPCVC_Track1_Sample_Solution 或项目根目录运行）：
  python export_onnx_mobileclip_layer_imitation.py --checkpoint LPCV2025_Track1_Winning_Solution/output/40_469.pt
  python export_onnx_mobileclip_layer_imitation.py --checkpoint /path/to/40_469.pt --lpcv_root /path/to/LPCV2025_Track1_Winning_Solution
"""
import os
import sys
import copy
import argparse
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
ONNX_DIR = os.path.join(SCRIPT_DIR, "exported_onnx_mobileclip_layer_imitation")
DEVICE = torch.device("cpu")
IMAGE_SIZE = 224
CONTEXT_LENGTH = 77


def get_lpcv_paths(checkpoint_path, lpcv_root=None):
    ckpt_abs = os.path.abspath(checkpoint_path)
    if lpcv_root is None:
        parent = os.path.dirname(ckpt_abs)
        lpcv_root = os.path.dirname(parent) if os.path.basename(parent) == "output" else parent
    lpcv_root = os.path.abspath(lpcv_root)
    pretrained_path = os.path.join(lpcv_root, "weight", "mobileclip_s1.pt")
    return ckpt_abs, lpcv_root, pretrained_path


# --------------- PadFix + Text Wrapper（与赛事规范一致，与 export_onnx_mobileclip 对齐）---------------
class ClipPadFixDSPFriendly(torch.nn.Module):
    """
    专为高通 DSP/NPU 设计的 PadFix（与 export_onnx_mobileclip.py 一致）。
    全 float32、严格上三角 MatMul、无 Where/Arange/Clamp/Min/Max，避免 DSP DMA 错误。
    """
    def __init__(self, context_length=77):
        super().__init__()
        self.register_buffer("eos_id", torch.tensor(49407.0, dtype=torch.float32))
        W = torch.triu(torch.ones(context_length, context_length, dtype=torch.float32), diagonal=1)
        self.register_buffer("W_strict_upper", W)

    def forward(self, clip_token_ids):
        ids_f = clip_token_ids.to(torch.float32)
        is_eos_f = (ids_f == self.eos_id).to(torch.float32)
        eos_to_left = torch.matmul(is_eos_f, self.W_strict_upper)
        mask_f = (eos_to_left < 0.5).to(torch.float32)
        fixed_ids_f = ids_f * mask_f
        return fixed_ids_f.to(torch.int64)


class TextEncoderClipInputWrapper(torch.nn.Module):
    """text 输入 int32 (1,77) -> PadFix(DSP-friendly) -> text_encoder。"""
    def __init__(self, clip_model):
        super().__init__()
        self.pad_fix = ClipPadFixDSPFriendly(context_length=CONTEXT_LENGTH)
        self.text_module = clip_model.text_encoder

    def forward(self, clip_token_ids):
        ids = clip_token_ids.to(torch.int64) if clip_token_ids.dtype != torch.int64 else clip_token_ids
        fixed = self.pad_fix(ids)
        return self.text_module(text_tokens=fixed, key_padding_mask=None)


# --------------- Image Encoder Wrapper（输出已 L2 归一化）---------------
class LayerImitationImageEncoderWrapper(torch.nn.Module):
    """输入 [0,1] 图像 (1,3,224,224)，输出 L2 归一化后的 embedding。"""
    def __init__(self, clip_model):
        super().__init__()
        self.clip = clip_model

    def forward(self, images):
        # 不在此做 L2 norm，与 inference 里统一在推理端归一化一致
        return self.clip.encode_image(images, normalize=False)


def main():
    ap = argparse.ArgumentParser(description="Export LPCV Layer Imitation MobileCLIP-S1 to ONNX")
    ap.add_argument("--checkpoint", type=str, required=True, help="层融合权重路径，如 LPCV2025_Track1_Winning_Solution/output/40_469.pt")
    ap.add_argument("--lpcv_root", type=str, default=None, help="LPCV 方案根目录，默认由 checkpoint 路径推断")
    ap.add_argument("--output_dir", type=str, default=ONNX_DIR, help="ONNX 输出目录")
    args = ap.parse_args()

    ckpt_path, lpcv_root, pretrained_path = get_lpcv_paths(args.checkpoint, args.lpcv_root)
    if lpcv_root not in sys.path:
        sys.path.insert(0, lpcv_root)

    if not os.path.isfile(ckpt_path):
        print(f"Error: checkpoint not found: {ckpt_path}")
        sys.exit(1)
    if not os.path.isfile(pretrained_path):
        print(f"Error: LPCV pretrained not found: {pretrained_path}")
        sys.exit(1)

    print("Loading LPCV mobileclip & train (compress_model)...")
    import mobileclip
    from train import compress_model, GROUP1, GROUP2

    print(f"Loading full model from {pretrained_path}")
    full_model, _, _ = mobileclip.create_model_and_transforms(
        "mobileclip_s1", pretrained=pretrained_path, reparameterize=False
    )
    full_model = full_model.to(DEVICE)
    full_model = full_model.to(torch.float32)
    full_model.eval()

    print("Applying layer merge (compress_model) and loading checkpoint...")
    img_encoder = full_model.image_encoder.model
    compressed = compress_model(copy.deepcopy(img_encoder), 4, GROUP1, GROUP2)
    ckpt = torch.load(ckpt_path, weights_only=True, map_location="cpu")
    compressed.load_state_dict(ckpt["state_dict"], strict=True)
    full_model.image_encoder.model = compressed

    print("Reparameterizing the fused model for inference...")
    from mobileclip.modules.common.mobileone import reparameterize_model
    full_model = reparameterize_model(full_model)
    full_model.eval()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"ONNX 输出目录: {os.path.abspath(args.output_dir)}")

    image_encoder = LayerImitationImageEncoderWrapper(full_model)
    text_encoder = TextEncoderClipInputWrapper(full_model)
    image_encoder.eval()
    text_encoder.eval()

    dummy_image = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32, device=DEVICE)
    dummy_text = torch.randint(0, 49408, (1, CONTEXT_LENGTH), dtype=torch.int32, device=DEVICE)

    image_filename = "mobileclip_s1_layer_imitation_image_224x224.onnx"
    text_filename = "mobileclip_s1_layer_imitation_text_clip_input.onnx"
    image_onnx_path = os.path.join(args.output_dir, image_filename)
    text_onnx_path = os.path.join(args.output_dir, text_filename)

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

    print("\nLPCV Layer Imitation MobileCLIP-S1 ONNX 导出完成。")
    print("文本编码器输入：CLIP token IDs（int32, 1x77），仅 PadFix（DSP-friendly，与 export_onnx_mobileclip 一致）。")
    print("\n推理时文本预处理（与赛事一致）：")
    print("  from transformers import CLIPTokenizer")
    print("  tokenizer = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')")
    print("  tokenizer.add_special_tokens({'cls_token': tokenizer.eos_token})")
    print("  tokens = tokenizer(text, padding='max_length', truncation=True, max_length=77, return_tensors='pt')")
    print("  text_input = tokens['input_ids'].numpy().astype(np.int32)  # shape (1, 77)")
    print(f"\n📁 导出的模型文件：")
    print(f"   Image: {image_filename}")
    print(f"   Text:  {text_filename}")


if __name__ == "__main__":
    main()
