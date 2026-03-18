## LPCV Challenge Track1 Retrieval Repo

本仓库包含 2025 LPCVC Track1 图文检索相关代码与脚本，包括：

- **检索脚本**：`run_retrieval.py`、`run_mobileclip_retrieval.py`、`run_dinov3clip_retrieval.py` 等
- **模型与特征**：`dinov3clip/`、`ml-mobileclip/`、`open_clip/`、`Qwen3-VL-Embedding/`
- **示例与文档**：`sample/`、`docs/`，以及若干 `README_*.md`

### 数据与大文件（默认不入库）

以下目录/文件体积较大，已在 `.gitignore` 中忽略，**不建议推送到 GitHub**：

- `annotations/`、`annotations_*.zip`
- `coco/`
- COCO image info zip：`image_info_test2014.zip`、`image_info_test2017.zip`
- 各类模型权重、导出的 ONNX（`*.pt`、`*.pth`、`*.ckpt`、`*.onnx`、`exported_onnx_*/`）

如需自己训练/评测，请在本地准备对应数据与权重，结构与当前保持一致即可。

### 本地配置

- 通用配置：`config/`
- 本地私有配置（已忽略）：`config.local.py`、`local_config.py`

### 使用建议

1. 先阅读 `README_SCRIPTS.md` 和 `README_RESULTS.md` 了解各脚本作用与指标。
2. 根据需要准备 COCO 标注与图片目录（建议放在 `annotations/` 与 `coco/`）。
3. 安装对应依赖并运行各 `run_*.py` 脚本进行检索与评测。

