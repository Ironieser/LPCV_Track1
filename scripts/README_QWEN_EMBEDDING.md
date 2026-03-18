# Qwen3-VL-Embedding 使用说明

`run_qwen_embedding_baseline.py` 依赖 `scripts/qwen3_vl_embedding.py` 中的 `Qwen3VLEmbedder`。

## 获取 qwen3_vl_embedding.py

从官方仓库下载并放到本目录（与 `__init__.py` 同级）：

- **Hugging Face**: https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/tree/main/scripts  
  下载 `qwen3_vl_embedding.py` 到当前 `scripts/` 目录。

- 依赖：`transformers`（需支持 Qwen3VL）、`qwen_vl_utils` 等，见官方 README。

## 输入格式（与官方 example 一致）

- 图像：`{"image": 本地绝对路径}` 或 `{"image": "https://..."}` 或 PIL Image
- 文本：`{"text": "..."}`
- 调用：`embeddings = model.process(inputs)`，返回已 L2 归一化的 embedding。
