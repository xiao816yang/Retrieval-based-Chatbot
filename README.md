# 基于 BERT 的检索式聊天机器人

本地部署 BERT 句向量模型 + 余弦相似度检索 + Gradio Web 界面

> 课程实验 · Python · Hugging Face Transformers · ModelScope · Gradio

---

## 项目简介

一个**检索式**（非生成式）对话机器人：从零完成 BERT 模型本地部署，用 BERT 的 CLS 句向量表示用户提问，与知识库中问答做余弦相似度匹配后返回回复。

相比生成式大模型，检索式方案的特点是：部署硬件门槛低、响应快、回复可控、**无幻觉**；局限是只能回答知识库内的问题。

## 实现要点

- **模型部署**：ModelScope 国内镜像拉取 BERT 权重，Transformers 加载，from-scratch 完成本地部署流程。
- **知识库**：自建 100 条中文问答，JSON 结构化存储。
- **匹配逻辑**：BERT 句向量 + 余弦相似度，`top_k=3` 取相似度前三的问答合并输出，提升覆盖度。
- **Web 界面**：Gradio 搭建可视化对话界面，自定义 Markdown 组件。

**参数调优**（报告中的四个维度）：

| 参数 | 调整 | 作用 |
|---|---|---|
| `max_length` | 128 → 256 | 支持更长提问，避免长句截断丢失语义 |
| `batch_size` | 16 → 8 | 降低显存占用，低配设备稳定运行 |
| `top_k` | 1 → 3 | 多候选合并输出，减少无匹配情况 |
| 相似度阈值 | 0.1 → 0.15 | 过滤低相似无关匹配，减少答非所问 |

**遇到的问题与解决**：模型下载慢→阿里云 pip 镜像 + ModelScope 加速；GPU 显存溢出→减小 batch_size 并改用 CPU；长问句匹配不准→增大 max_length。

---

## 快速开始

```bash
pip install transformers gradio modelscope torch
python src/bert_chatbot.py      # 或打开 src/bert_chatbot.ipynb
# 浏览器访问 http://localhost:7860
```

> 需在 `src/` 目录准备 100 条问答的 JSON 知识库文件（见 notebook 中"准备对话数据集"单元格）。

## 目录结构

```
├── src/
│   ├── bert_chatbot.ipynb     原始实验 Notebook（含分步说明与截图对应）
│   └── bert_chatbot.py        由 Notebook 导出的脚本版
└── docs/
    └── 自然语言处理实验报告.docx   完整实验步骤、调优记录与总结
```

## 技术栈

Python · BERT · Hugging Face Transformers · ModelScope · Gradio · 余弦相似度检索
