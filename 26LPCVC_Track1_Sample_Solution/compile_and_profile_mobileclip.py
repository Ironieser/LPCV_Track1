"""
对 exported_onnx_mobileclip/ 下的 MobileCLIP-S1 ONNX 做编译与 profile。
I/O 与 LPCVC Track1 规范一致：
  - Image: float32, (1,3,224,224), 预处理 resize 224x224、/255、NCHW，不做 mean/std
  - Text:  int32, (1,77), tokenizer: openai/clip-vit-base-patch32, max_length=77, cls_token=eos_token
支持自动查找带标签的文件名（如 mobileclip_s1_image_224x224.onnx）。
"""
import qai_hub
import onnx
import os
import sys
import glob
import argparse

# --- Configuration（MobileCLIP 专用）---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) or "."
DEFAULT_ONNX_DIR = "exported_onnx_mobileclip"
DEFAULT_IDS_FILE = "last_compile_ids_mobileclip.txt"
LAYER_IMITATION_ONNX_DIR = "exported_onnx_mobileclip_layer_imitation"
LAYER_IMITATION_IDS_FILE = "last_compile_ids_layer_imitation.txt"
# --------------------------------------


def find_onnx_file(directory, pattern_prefix, prefer_simplified=False):
    """
    在目录中查找匹配的 ONNX 文件。
    优先查找精确匹配，否则查找包含 pattern_prefix 的文件；prefer_simplified 时优先选 *_simplified.onnx。
    
    Args:
        directory: ONNX 文件目录
        pattern_prefix: 文件名前缀模式（如 "mobileclip_s1_image"）
        prefer_simplified: 若 True，优先匹配 *_{pattern_prefix}*_simplified.onnx，没有再 fallback 到 *{pattern_prefix}*.onnx
    
    Returns:
        找到的文件路径，如果不存在则返回 None
    """
    if os.path.exists(pattern_prefix):
        return pattern_prefix
    
    pattern = os.path.join(directory, f"{pattern_prefix}*.onnx")
    matches = glob.glob(pattern)
    if not matches:
        return None

    if prefer_simplified:
        simplified = [m for m in matches if "_simplified.onnx" in m]
        if simplified:
            return max(simplified, key=os.path.getmtime)
    return max(matches, key=os.path.getmtime)


def run_profile(model, device, name=None, force_npu_only=False):
    """
    Submit a profile job for the model.
    force_npu_only: 若 True，使用 --compute_unit npu，仅在 NPU(HTP) 上执行，避免 DSP 触发 DMA 错误。
    """
    opts = "--max_profiler_iterations 100"
    if force_npu_only:
        opts += " --compute_unit npu"
    profile_job = qai_hub.submit_profile_job(
        model=model,
        device=device,
        options=opts,
        name=name  # 可选：为 profile job 设置一个描述性名字
    )
    return profile_job.job_id


def compile_model(model, device, input_specs, name=None, force_npu_only=False):
    """
    Submits a compile job for the model and returns the job instance.
    force_npu_only: 若 True，使用 --compute_unit npu，尽量把图放在 NPU(HTP) 上，避免 DSP 执行；
                    可缓解 "QnnDsp Dma execution failed err 1100" 类错误。
    """
    opts = "--target_runtime qnn_dlc --truncate_64bit_io"
    if force_npu_only:
        opts += " --compute_unit npu"
    compile_job = qai_hub.submit_compile_job(
        model=model,
        device=device,
        input_specs=input_specs,
        options=opts,
        name=name  # 可选：为编译 job 设置一个描述性名字
    )
    # IMPORTANT! 自动把 compile job 分享给 LPCVC 组织者，方便拉取与评估
    try:
        compile_job.modify_sharing(add_emails=["lowpowervision@gmail.com"])
    except Exception as e:
        # 共享失败不影响本地流程，只打印提醒
        print(f"Warning: failed to modify sharing for compile job {compile_job.job_id}: {e}")
    return compile_job.job_id


# 解析命令行参数
ap = argparse.ArgumentParser(description="Compile and profile MobileCLIP/MobileCLIP2 ONNX models")
ap.add_argument("--onnx_dir", type=str, default=None,
                help="ONNX 目录。默认 exported_onnx_mobileclip；layer 融合用 exported_onnx_mobileclip_layer_imitation")
ap.add_argument("--image_model", type=str, default=None,
                help="Image encoder ONNX 文件名（完整路径或前缀，如 'mobileclip_s1_layer_imitation_image_224x224.onnx'）")
ap.add_argument("--text_model", type=str, default=None,
                help="Text encoder ONNX 文件名（完整路径或前缀，如 'mobileclip_s1_layer_imitation_text_clip_input.onnx'）")
ap.add_argument("--ids_file", type=str, default=None,
                help="编译 job ID 保存文件，默认根据 onnx_dir 自动选择")
ap.add_argument("--force_npu", action="store_true",
                help="编译与 profile 使用 --compute_unit npu，避免 DSP 执行，可缓解 QnnDsp Dma execution failed err 1100")
ap.add_argument("--simplified", action="store_true",
                help="优先使用 *_simplified.onnx（与 export --simplify 对应），明确提交简化版")
ap.add_argument("--job_label", type=str, default=None,
                help="Job 名称前缀，如 'MobileCLIP-S1'、'MobileCLIP-S1-LayerImitation'、'MobileCLIP2-S4'")
args = ap.parse_args()

FORCE_NPU = getattr(args, "force_npu", False)
PREFER_SIMPLIFIED = getattr(args, "simplified", False)

# 确定 ONNX 目录与 ID 文件
if args.onnx_dir is None:
    ONNX_DIR = os.path.join(SCRIPT_DIR, DEFAULT_ONNX_DIR)
else:
    ONNX_DIR = os.path.join(SCRIPT_DIR, args.onnx_dir) if not os.path.isabs(args.onnx_dir) else args.onnx_dir
if args.ids_file is None:
    LAST_COMPILE_IDS_FILE = os.path.join(SCRIPT_DIR, LAYER_IMITATION_IDS_FILE if "layer_imitation" in ONNX_DIR else DEFAULT_IDS_FILE)
else:
    LAST_COMPILE_IDS_FILE = os.path.join(SCRIPT_DIR, args.ids_file) if not os.path.isabs(args.ids_file) else args.ids_file

if not os.path.exists(ONNX_DIR):
    print(f"Error: Directory '{ONNX_DIR}' not found.")
    print("  Layer 融合: 先运行 export_onnx_mobileclip_layer_imitation.py")
    print("  默认 S1: 先运行 export_onnx_mobileclip.py --clip_text_input")
    sys.exit(1)

# 自动查找 ONNX 文件（完整文件名时先尝试 ONNX_DIR 下直接路径）
def resolve_onnx_path(onnx_dir, arg_value, default_finder):
    if not arg_value:
        return default_finder()
    direct = os.path.join(onnx_dir, os.path.basename(arg_value))
    if os.path.isfile(direct):
        return direct
    return find_onnx_file(onnx_dir, arg_value) or arg_value

# 根据目录选择默认 image/text 前缀
if "layer_imitation" in ONNX_DIR:
    default_image_prefix = "mobileclip_s1_layer_imitation_image"
    default_text_prefix = "mobileclip_s1_layer_imitation_text"
else:
    default_image_prefix = "mobileclip_s1_image"
    default_text_prefix = "mobileclip_s1_text"

if args.image_model:
    IMAGE_ONNX_PATH = resolve_onnx_path(
        ONNX_DIR, args.image_model,
        lambda: find_onnx_file(ONNX_DIR, default_image_prefix, PREFER_SIMPLIFIED) or os.path.join(ONNX_DIR, "image_encoder.onnx")
    )
else:
    IMAGE_ONNX_PATH = find_onnx_file(ONNX_DIR, default_image_prefix, PREFER_SIMPLIFIED) or \
                      find_onnx_file(ONNX_DIR, "image_encoder", PREFER_SIMPLIFIED) or \
                      os.path.join(ONNX_DIR, "image_encoder.onnx")

if args.text_model:
    TEXT_ONNX_PATH = resolve_onnx_path(
        ONNX_DIR, args.text_model,
        lambda: find_onnx_file(ONNX_DIR, default_text_prefix, PREFER_SIMPLIFIED) or os.path.join(ONNX_DIR, "text_encoder.onnx")
    )
else:
    TEXT_ONNX_PATH = find_onnx_file(ONNX_DIR, default_text_prefix, PREFER_SIMPLIFIED) or \
                     find_onnx_file(ONNX_DIR, "text_encoder", PREFER_SIMPLIFIED) or \
                     os.path.join(ONNX_DIR, "text_encoder.onnx")

if not os.path.exists(IMAGE_ONNX_PATH):
    print(f"Error: Image encoder ONNX file not found: {IMAGE_ONNX_PATH}")
    print(f"Available files in {ONNX_DIR}:")
    for f in glob.glob(os.path.join(ONNX_DIR, "*.onnx")):
        print(f"  - {os.path.basename(f)}")
    sys.exit(1)

if not os.path.exists(TEXT_ONNX_PATH):
    print(f"Error: Text encoder ONNX file not found: {TEXT_ONNX_PATH}")
    print(f"Available files in {ONNX_DIR}:")
    for f in glob.glob(os.path.join(ONNX_DIR, "*.onnx")):
        print(f"  - {os.path.basename(f)}")
    sys.exit(1)

print(f"Loading ONNX Image Encoder from {os.path.basename(IMAGE_ONNX_PATH)}...")
onnx_img_model = onnx.load(IMAGE_ONNX_PATH)
try:
    onnx.checker.check_model(onnx_img_model)
    print("Image ONNX model is valid ✅")
except onnx.checker.ValidationError as e:
    print("Image ONNX model validation failed ❌")
    print(e)

print(f"\nLoading ONNX Text Encoder from {os.path.basename(TEXT_ONNX_PATH)}...")
onnx_txt_model = onnx.load(TEXT_ONNX_PATH)
try:
    onnx.checker.check_model(onnx_txt_model)
    print("Text ONNX model is valid ✅")
except onnx.checker.ValidationError as e:
    print("Text ONNX model validation failed ❌")
    print(e)

target_device = qai_hub.Device("XR2 Gen 2 (Proxy)")

# 与 LPCVC Track1 规范一致：Image float32 (1,3,224,224) [0,1]；Text int32 (1,77) CLIP token IDs
job_name_suffix = "LayerImitation" if "layer_imitation" in ONNX_DIR else "S1"
default_label = f"MobileCLIP-{job_name_suffix}"
JOB_LABEL = args.job_label or default_label
print(f"\nSubmitting compilation jobs to QAI Hub ({JOB_LABEL})...")
if PREFER_SIMPLIFIED:
    print("  (使用 *_simplified.onnx)")
if FORCE_NPU:
    print("  (使用 --compute_unit npu，避免 DSP 执行)")
img_id = compile_model(
    model=onnx_img_model,
    device=target_device,
    input_specs={"image": (1, 3, 224, 224)},  # float32, [0,1], 预处理: resize 224x224, /255, NCHW
    name=f"{JOB_LABEL}_ImageEncoder_224x224",
    force_npu_only=FORCE_NPU,
)
txt_id = compile_model(
    model=onnx_txt_model,
    device=target_device,
    input_specs={"text": ((1, 77), "int32")},  # 规范要求 int32，tokenizer: openai/clip-vit-base-patch32, max_length=77
    name=f"{JOB_LABEL}_TextEncoder_CLIPInput",
    force_npu_only=FORCE_NPU,
)

print(f"Image compilation job ID: {img_id}")
print(f"Text compilation job ID: {txt_id}")

with open(LAST_COMPILE_IDS_FILE, "w") as f:
    f.write(f"{img_id}\n{txt_id}\n")
print(f"Compile IDs written to {LAST_COMPILE_IDS_FILE}")

print("\nSubmitting profiling jobs to QAI Hub...")
run_profile(
    model=qai_hub.get_job(img_id).get_target_model(),
    device=target_device,
    name=f"{JOB_LABEL}_ImageEncoder_Profile",
    force_npu_only=FORCE_NPU,
)
run_profile(
    model=qai_hub.get_job(txt_id).get_target_model(),
    device=target_device,
    name=f"{JOB_LABEL}_TextEncoder_Profile",
    force_npu_only=FORCE_NPU,
)
print("Profiling jobs submitted for both models.")
