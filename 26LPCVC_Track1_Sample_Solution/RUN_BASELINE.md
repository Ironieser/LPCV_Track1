# 官方 Sample 跑通与测速（Baseline）

在 H100 上跑的速度不能代表提交后的真实速度。应先在官方流程里跑通 sample，在 **QAI Hub 的目标设备（XR2 Gen 2）** 上测速作为 baseline。

## 1. 环境与依赖

```bash
cd /data/wangyang/sx/LPCV-Challenge-track1/26LPCVC_Track1_Sample_Solution
pip install -r requirements.txt
```

需要：Python 3.9+、torch、qai_hub、qai_hub_models、CLIP 等（见 `requirements.txt`）。  
**QAI Hub**：需按 [25LPCVC_AIHub_Guide](https://github.com/lpcvai/25LPCVC_AIHub_Guide) 配置账号/Token，否则 `compile_and_profile` 和 `upload_dataset`、`inference` 无法在 AI Hub 上跑。

## 2. 数据准备

Sample 默认假设数据在本地目录：

- **图片**：`dataset/images/`（任意 `.jpg/.png/.jpeg/.webp`）
- **文本 CSV**：`dataset/txt_list.csv`，第二列为 text prompt（与图片顺序对应或按题给格式）
- **Inference 评估**：`inference.py` 里会读 `txt_list` 和 `img_list` 两个 CSV 做 ground truth，需在脚本里改成你当前数据路径（见下方「4. 跑推理」）

若你当前数据在主项目别处，可做软链或改 `upload_dataset.py` 里的路径：

- `upload_dataset.py`：`image_folder = "dataset/images"`、`csv_path = "dataset/txt_list.csv"`

## 3. 跑通流程（4 步）

### Step 1：导出 ONNX（本地）

```bash
python export_onnx.py
```

会生成 `exported_onnx/image_encoder.onnx`、`exported_onnx/text_encoder.onnx`。  
若报错，检查 `qai_hub_models` 和 CLIP 是否安装正确。

### Step 2：编译 + 测速（QAI Hub，得到 baseline 速度）

```bash
python compile_and_profile.py
```

- 把两个 ONNX 上传到 QAI Hub，对 **XR2 Gen 2 (Proxy)** 编译（即提交时的目标设备）。
- 会提交 **profiling job**（约 100 次迭代），速度结果在 QAI Hub 上查看，这就是 **真实设备上的 baseline 速度**。
- 脚本会打印 **Image / Text 的 compile job ID**（后面 inference 要填）。

### Step 3：上传数据集到 AI Hub

```bash
python upload_dataset.py
```

- 会打印 **image 的 dataset_id** 和 **text 的 dataset_id**（或一次上传两种，看脚本实现）。
- 把这两个 ID 记下来，填进 `inference.py`。

### Step 4：跑推理并算 Recall@10

在 `inference.py` 里填好：

- `tasks["image"]["compiled_id"]` = Step 2 的 image 编译 job ID  
- `tasks["image"]["dataset_id"]` = Step 3 的 image dataset ID  
- `tasks["text"]["compiled_id"]` = Step 2 的 text 编译 job ID  
- `tasks["text"]["dataset_id"]` = Step 3 的 text dataset ID  
- `parse_ground_truth(txt_list, img_list)` 用到的 **txt_list / img_list** CSV 路径改成你当前数据（与赛题格式一致）。

然后：

```bash
python inference.py
```

结束后会打印 Recall@10，可作为 **精度 baseline**；速度 baseline 以 Step 2 在 QAI Hub 上的 profiling 结果为准。

## 4. 速度 Baseline 小结

- **真实速度**：只看 QAI Hub 上对 **XR2 Gen 2 (Proxy)** 的 profiling 结果（Step 2），不要以 H100 本地推理时间为准。
- **精度 baseline**：用同一份数据跑完 Step 1–4，得到 Recall@10，便于和你自己的模型对比。

## 5. 若你数据在主项目其他目录

例如数据在 `/data/wangyang/sx/LPCV-Challenge-track1/data/` 下：

- 在 sample 目录下建 `dataset` 并软链：  
  `ln -s /path/to/your/images dataset/images`  
  或直接改 `upload_dataset.py` 里 `image_folder`、`csv_path`。
- 若赛题提供 `img_list.csv` / `txt_list.csv`，把它们放到 `dataset/` 并在 `inference.py` 里把 `parse_ground_truth(txt_list, img_list)` 的路径指过去。

按上述顺序跑通并记录 profiling 时间与 Recall@10，即可得到官方 sample 的 baseline，再在 H100 上对比自己的模型时就有参照。

---

## 6. 导出、编译提交与共享权限（提交赛题用）

提交模型给 LPCVC 时需完成三件事：**导出 ONNX → 在 QAI Hub 上编译 → 将模型访问权限共享给 Qualcomm AI Hub**。

### 6.1 导出与编译（二选一）

- **Baseline（CLIP）**  
  1. `python export_onnx.py` → 生成 `exported_onnx/`  
  2. `python compile_and_profile.py` → 编译并测速，**会自动把编译结果共享给 lowpowervision@gmail.com**

- **MobileCLIP**  
  1. `python export_onnx_mobileclip.py` → 生成 `exported_onnx_mobileclip/`  
  2. `python compile_and_profile_mobileclip.py` → 编译并测速，**同样会自动共享给 lowpowervision@gmail.com**

### 6.2 共享权限（Qualcomm AI Hub）

脚本已在编译成功后自动执行：

- 将**编译产物（compiled model）**的访问权限分享给 **lowpowervision@gmail.com**（Qualcomm AI Hub / LPCVC 组织方）。
- 无需手动在网页上操作；若自动共享失败会打印 `Warning`，届时可在 [Qualcomm AI Hub](https://app.aihub.qualcomm.com/) 对应 Job 页面里手动添加 **lowpowervision@gmail.com** 为共享对象。

### 6.3 提交简化版（一键流程）

若已用 `export_onnx_mobileclip.py --clip_text_input --simplify` 导出并得到 `*_simplified.onnx`，在 **26LPCVC_Track1_Sample_Solution** 目录下、**已配置好 qai_hub 的 conda 环境**中执行：

```bash
cd /data/wangyang/sx/LPCV-Challenge-track1/26LPCVC_Track1_Sample_Solution
python compile_and_profile_mobileclip.py --simplified
```

- **不加 `--simplified`**：脚本按「同前缀下修改时间最新」选 ONNX（若刚导出过 simplified 则通常是简化版，但不保证）。
- **加 `--simplified`**：明确优先使用 `*_simplified.onnx`，保证提交的是简化版。
- 编译成功后会自动将 Job 共享给 **lowpowervision@gmail.com**；**Image / Text 的 compile job ID** 写入 `last_compile_ids_mobileclip.txt`，赛题提交时填这两个 **Job ID**（不是 Model ID）。

### 6.4 提交检查清单

- [ ] 已在目标设备 **XR2 Gen 2 (Proxy)** 上完成编译  
- [ ] 编译 Job 已共享给 **lowpowervision@gmail.com**（脚本自动或手动补做）  
- [ ] 记下 **Image / Text 的 compile job ID**，赛题提交时可能需要填写

### 6.5 故障排查：QnnDsp Dma execution failed (err 1100)

若 **Profile** 或 **Inference** 报错：`QnnDsp <E> Dma execution failed on the skel side. result = 1100`、`Graph ... failed in execution with err 1100`，说明部分图在 DSP 上执行时失败。可尝试**仅使用 NPU (HTP)**，避免 DSP：

1. **重新编译**（默认 ckpt、不融合的 MobileCLIP）：
   ```bash
   python compile_and_profile_mobileclip.py --force_npu
   ```
   会使用 `--compute_unit npu`，编译与 profile 都只在 NPU 上执行。

2. **推理时**若使用的是上述编译得到的 Job ID，需加上 `--force_npu`：
   ```bash
   python inference_with_ids.py --image_compiled_id <新image_job_id> --text_compiled_id <新text_job_id> --force_npu
   ```

若仍失败，可改用**层融合**版本（`export_onnx_mobileclip_layer_imitation.py` + `compile_and_profile_mobileclip.py --onnx_dir exported_onnx_mobileclip_layer_imitation`）作为可跑通的备选。
