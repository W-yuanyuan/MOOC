# MOOC 智能推荐系统

> 基于大模型增强神经协同过滤（LLM-Enhanced NCF）的 Coursera 课程推荐系统，支持老用户个性化推荐与新用户冷启动。

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/) [![Streamlit](https://img.shields.io/badge/Streamlit-Latest-FF4B4B.svg)](https://streamlit.io/) [![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

---

## 项目简介

MOOC 智能推荐系统是一个面向 Coursera 课程平台的个性化推荐 Demo，旨在解决推荐系统中两个核心难题：

1. **老用户个性化推荐**：基于用户历史交互数据，通过 NCF（Neural Collaborative Filtering）+ LLM 课程语义向量 融合的方式，给出 Top-10 课程推荐，并生成自然语言推荐理由。
2. **新用户冷启动**：在没有历史行为的情况下，根据用户主动选择的兴趣标签进行关键词匹配分发，并在无匹配时降级到热门课程。

数据集基于 Coursera 的课程与评价数据，最终模型在 287,807 用户 × 623 课程 的交互矩阵上训练。

---

## 核心特性

- 🧠 **大模型增强的 NCF**：在传统 user/item 嵌入的基础上，引入 LLM 抽取的 768 维课程语义向量，三路融合后送入 MLP，显著提升语义泛化能力
- 🎯 **冷启动友好**：新用户通过兴趣标签即可获得首屏推荐，无需等待行为积累
- 💬 **动态推荐理由**：根据用户历史学习路径，自动生成贴合情境的推荐语，而非冷冰冰的得分数字
- ⚡ **推理即服务**：基于 Streamlit 提供可视化界面，单例缓存模型权重，启动即用
- 📉 **标准评测集**：覆盖 9 类场景的 30 条评测用例 + 自动评测脚本，量化追踪迭代效果

---

## 系统架构

```
            ┌──────────────┐
            │  Streamlit   │  (app.py)
            └──────┬───────┘
                   │
        ┌──────────┴──────────┐
        │                     │
   老用户 (UID)            新用户 (Tags)
        │                     │
        ▼                     ▼
   ┌─────────┐         ┌──────────────┐
   │ NCF 推理│         │ 关键词标签匹配│
   │  (model)│         │  (fallback: │
   │ + LLM   │         │   热门课程)   │
   │  课程向量│         └──────┬───────┘
   └────┬────┘                │
        │                     │
        └──────────┬──────────┘
                   ▼
            推荐结果 + 理由
```

---

## 技术栈

- **前端 / 交互**：Streamlit
- **深度学习**：PyTorch + 自定义 `LLM_Enhanced_NCF`
- **数据处理**：Pandas + tqdm
- **预训练语义**：通过 `extract_course_embeddings.py` 离线生成课程 embedding
- **负采样**：1:4 随机负采样构建训练集

---

## 项目结构

```
MOOC/
├── app.py                       # Streamlit 入口与 UI 路由
├── recommender.py               # 推荐核心逻辑（NCF 推理 / 冷启动 / 理由生成）
├── model.py                     # LLM_Enhanced_NCF 网络定义
├── data_preprocessing.py        # 数据预处理 + 1:4 负采样
├── extract_course_embeddings.py # LLM 课程向量离线抽取
├── eda.py                       # 探索性数据分析（稀疏度 / 评分分布等）
├── train_model.ipynb            # 模型训练 Notebook
├── data/
│   ├── Coursera_courses.csv     # 课程元数据
│   ├── Coursera_reviews.csv     # 原始评价（构建交互用）
│   ├── train_dataset.csv        # 含负采样的训练集
│   └── course_embeddings.pt     # LLM 抽取的课程语义向量
├── mooc_recommendation_model.pth # 训练好的模型权重
└── requirements.txt
```

---

## 快速开始

### 1. 环境准备

```bash
pip install -r requirements.txt
```

依赖：`streamlit`, `torch`, `pandas`（开发期还有 `tqdm`、`numpy` 等）。

### 2. 启动应用

```bash
streamlit run app.py
```

浏览器自动打开 `http://localhost:8501`。

### 3. 使用方式

- **老用户**：在登录页输入 User ID（范围 0–287807），系统调用 NCF 模型返回 Top-10 推荐
- **新用户**：在注册页选择感兴趣标签（如 Python / Machine Learning 等），系统通过关键词匹配分发课程

---

## 模型说明

### LLM_Enhanced_NCF

```python
class LLM_Enhanced_NCF(nn.Module):
    def __init__(self, num_users, num_items, embed_dim=64, llm_dim=768):
        # user/item embedding + LLM 课程向量三路融合
        # fusion_dim = 64 + 64 + 768 = 896
        # MLP: 896 -> 256 -> 64 -> 1
```

融合方式：

```
fused = [user_emb; item_emb; llm_course_emb]  # concat
score = MLP(fused)
```

LLM 课程向量由 `extract_course_embeddings.py` 离线生成（如基于 Sentence-Transformers / 课程标题与描述抽取），保存为 `course_embeddings.pt`。

### 冷启动策略

```python
mask = courses_df['name'].str.contains('|'.join(tags), case=False, na=False)
```

无匹配时降级到 `courses_df.head(10)` 热门课程，并在 UI 提示降级状态。

---

## 数据规模

| 维度 | 数值 |
|------|------|
| 用户数 | 287,807 |
| 课程数 | 623 |
| 训练样本（正+负） | 正样本 × 5（1:4 负采样） |
| 课程语义向量维度 | 768 |

> 完整 EDA 见 `eda.py`，可输出稀疏度、评分分布等指标。

---

## 关于作者

- 学校：马来亚大学（University of Malaya）
- 专业：数据科学硕士（Master of Data Science）

## 许可协议

MIT License。数据集版权归 Coursera 与原始发布者所有，本项目仅用于学习与研究。