# DINOv3-CLIP 配置指南

## 🔐 获取访问权限

DINOv3 模型需要 Hugging Face 的 **gated 访问权限**。

### 步骤 1：申请访问

1. 访问 [facebook/dinov3-vitb16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m)
2. 点击页面上的 **"Request access"** 按钮
3. 填写表单并提交（通常几分钟内会批准）

### 步骤 2：获取 HF Token

1. 登录 [Hugging Face](https://huggingface.co/)
2. 进入 [Settings → Access Tokens](https://huggingface.co/settings/tokens)
3. 点击 **"New token"**
4. 选择权限：
   - Token type: **Read**
   - Name: `dinov3_access`（任意名称）
5. 复制生成的 token（形如 `hf_xxxxxxxxxxxxx`）

### 步骤 3：配置环境变量

```bash
# 临时配置（当前终端会话）
export HF_TOKEN="hf_xxxxxxxxxxxxx"

# 永久配置（添加到 ~/.bashrc 或 ~/.zshrc）
echo 'export HF_TOKEN="hf_xxxxxxxxxxxxx"' >> ~/.bashrc
source ~/.bashrc
```

### 步骤 4：运行检索

配置好 token 后，再次运行：

```bash
python run_retrieval.py --data_dir sample
```

现在 DINOv3-CLIP 应该能正常运行并输出 Recall@10 结果。

---

## 🚀 无需权限的替代方案

如果不想申请 DINOv3 访问权限，pipeline 会自动跳过该模型，其他 4 个模型（CLIP / SigLIP / SigLIP2 / MobileCLIP）仍可正常运行。

**当前最佳模型**：**MobileCLIP-S2**（Recall@10 = 0.8950）

---

## 📊 预期结果（有 DINOv3 访问权限）

```
--- DINOv3-CLIP (duriantaco adapter) ---
  加载 adapter checkpoint...
  加载 CLIP: ViT-L-14 (laion2b_s32b_b82k)
  加载 DINOv3: facebook/dinov3-vitb16-pretrain-lvd1689m
  加载 adapter...
  编码图像 (DINOv3 + adapter)...
  编码文本 (CLIP)...
Recall@10: 0.XXXX
```

---

## ❓ 常见问题

### Q1: 申请访问后还是 401 错误？
**A**: 确保：
1. 访问已批准（检查邮箱或 HF 通知）
2. Token 有 "Read access to contents of all public gated repos" 权限
3. 环境变量正确设置：`echo $HF_TOKEN`

### Q2: 可以用其他 DINO 模型吗？
**A**: duriantaco adapter 专为 `facebook/dinov3-vitb16-pretrain-lvd1689m` 训练。使用其他模型需重新训练 adapter。

### Q3: DINOv3-CLIP 性能如何？
**A**: 根据 duriantaco 的论文，COCO 5k 检索：
- i2t R@10: 81.40
- t2i R@10: 72.37
- 比 CLIP ViT-B/16 强，但弱于 CLIP ViT-L/14（因为未用图文对训练）

---

## 🔗 相关链接

- [DINOv3-CLIP GitHub](https://github.com/duriantaco/dinov3clip)
- [DINOv3 模型卡](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m)
- [Hugging Face Token 文档](https://huggingface.co/docs/hub/security-tokens)
