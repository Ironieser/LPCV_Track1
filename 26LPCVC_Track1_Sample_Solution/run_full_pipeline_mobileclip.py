#!/usr/bin/env python3
"""
MobileCLIP-S1 一键流水线：export_onnx_mobileclip → [upload_dataset] → compile_and_profile_mobileclip → inference
与 run_full_pipeline.py 对应，使用独立 ONNX 目录与 compile ID 文件，不覆盖原 CLIP 流水线。
在 26LPCVC_Track1_Sample_Solution 目录下运行：python run_full_pipeline_mobileclip.py
"""
import argparse
import re
import subprocess
import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LAST_COMPILE_IDS_FILE = "last_compile_ids_mobileclip.txt"


def run(cmd, capture=False, check=True):
    """在 SCRIPT_DIR 下执行命令。capture=True 时返回 (returncode, stdout, stderr)。"""
    if isinstance(cmd, str):
        cmd = [sys.executable, cmd] if cmd.endswith(".py") else cmd.split()
    elif not isinstance(cmd, list):
        cmd = list(cmd)
    if not os.path.isabs(cmd[0]) and cmd[0].endswith(".py"):
        cmd[0] = os.path.join(SCRIPT_DIR, cmd[0])
    kwargs = {"cwd": SCRIPT_DIR, "check": check, "text": True}
    if capture:
        kwargs["capture_output"] = True
    else:
        kwargs["stdout"] = None
        kwargs["stderr"] = None
    result = subprocess.run(cmd, **kwargs)
    if capture:
        return result.returncode, result.stdout or "", result.stderr or ""
    return result.returncode


def main():
    ap = argparse.ArgumentParser(description="MobileCLIP: Export → [Upload] → Compile → Inference")
    ap.add_argument("--image_dataset_id", type=str, default="", help="已有 image 数据集 ID，与 --text_dataset_id 同时给出则跳过 upload")
    ap.add_argument("--text_dataset_id", type=str, default="", help="已有 text 数据集 ID")
    args_top = ap.parse_args()

    os.chdir(SCRIPT_DIR)
    use_existing_dataset = bool(args_top.image_dataset_id and args_top.text_dataset_id)

    print("=" * 60)
    print("Step 1/4: export_onnx_mobileclip.py")
    print("=" * 60)
    run("export_onnx_mobileclip.py")
    print()

    if use_existing_dataset:
        print("=" * 60)
        print("Step 2/4: upload_dataset.py（已跳过，使用已有 dataset_id）")
        print("=" * 60)
        image_dataset_id = args_top.image_dataset_id
        text_dataset_id = args_top.text_dataset_id
        print(f"  image_dataset_id: {image_dataset_id}")
        print(f"  text_dataset_id:  {text_dataset_id}")
        print()
    else:
        print("=" * 60)
        print("Step 2/4: upload_dataset_mobileclip.py（256×256 + open_clip tokenizer）")
        print("=" * 60)
        code, out, err = run("upload_dataset_mobileclip.py", capture=True)
        if code != 0:
            print(err or out)
            sys.exit(1)
        for line in out.splitlines():
            if "Processed" in line or "Dataset(" in line or "shape" in line:
                print(" ", line.strip())
        dataset_ids = re.findall(r"Dataset\(id='([^']+)'", out)
        if len(dataset_ids) < 2:
            print("无法从 upload_dataset_mobileclip 输出中解析到 2 个 dataset_id:", out[:500])
            sys.exit(1)
        image_dataset_id, text_dataset_id = dataset_ids[0], dataset_ids[1]
        print(f"  image_dataset_id: {image_dataset_id}")
        print(f"  text_dataset_id:  {text_dataset_id}")
        print()

    print("=" * 60)
    print("Step 3/4: compile_and_profile_mobileclip.py（会等待编译完成）")
    print("=" * 60)
    code = run("compile_and_profile_mobileclip.py", capture=False)
    if code != 0:
        sys.exit(code)
    ids_file = os.path.join(SCRIPT_DIR, LAST_COMPILE_IDS_FILE)
    if not os.path.isfile(ids_file):
        print(f"未找到 {LAST_COMPILE_IDS_FILE}，请检查 compile_and_profile_mobileclip 是否正常完成")
        sys.exit(1)
    with open(ids_file) as f:
        lines = f.read().strip().splitlines()
    if len(lines) < 2:
        sys.exit(1)
    image_compiled_id, text_compiled_id = lines[0].strip(), lines[1].strip()
    print(f"  已读取 image_compiled_id: {image_compiled_id}, text_compiled_id: {text_compiled_id}")
    print()

    print("=" * 60)
    print("Step 4/4: inference_with_ids.py")
    print("=" * 60)
    cmd = [
        sys.executable,
        os.path.join(SCRIPT_DIR, "inference_with_ids.py"),
        "--image_compiled_id", image_compiled_id,
        "--text_compiled_id", text_compiled_id,
        "--image_dataset_id", image_dataset_id,
        "--text_dataset_id", text_dataset_id,
    ]
    code = subprocess.run(cmd, cwd=SCRIPT_DIR).returncode
    if code != 0:
        sys.exit(code)
    print()
    print("MobileCLIP Pipeline 完成.")


if __name__ == "__main__":
    main()
