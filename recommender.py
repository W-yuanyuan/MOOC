# recommender.py
import streamlit as st
import torch
import pandas as pd
import random
from model import LLM_Enhanced_NCF


@st.cache_resource
def load_system_environment():
    """单例模式加载所有数据和模型权重"""
    courses_df = pd.read_csv("./data/Coursera_courses.csv")
    courses_df['name'] = courses_df['name'].fillna("未知课程")

    unique_items = courses_df['course_id'].unique()
    item2id = {item: idx for idx, item in enumerate(unique_items)}
    id2item = {idx: item for item, idx in item2id.items()}

    course_embeddings = torch.load("./data/course_embeddings.pt", map_location='cpu')

    try:
        train_df = pd.read_csv("./data/train_dataset.csv")
        pos_df = train_df[train_df['label'] == 1.0]
        user_history = pos_df.groupby('user_id')['item_id'].apply(list).to_dict()
    except Exception as e:
        print(f"历史数据加载警告: {e}")
        user_history = {}

    NUM_USERS = 287808
    NUM_ITEMS = 623
    model = LLM_Enhanced_NCF(num_users=NUM_USERS, num_items=NUM_ITEMS)
    model.load_state_dict(torch.load("mooc_recommendation_model.pth", map_location='cpu'))
    model.eval()

    return model, courses_df, unique_items, id2item, course_embeddings, user_history


def get_ncf_recommendations(uid, model, unique_items, id2item, course_embeddings):
    """执行 PyTorch 推理，返回 Top 10 课程的得分和索引"""
    all_item_indices = list(id2item.keys())
    user_tensor = torch.tensor([uid] * len(all_item_indices), dtype=torch.long)
    item_tensor = torch.tensor(all_item_indices, dtype=torch.long)

    llm_embs = [course_embeddings.get(str(raw_id), torch.zeros(768)) for raw_id in unique_items]
    llm_tensor = torch.stack(llm_embs)

    with torch.no_grad():
        scores = model(user_tensor, item_tensor, llm_tensor)

    return torch.topk(scores, 10)


def generate_dynamic_reason(history_items, id2item, courses_df, course_name):
    """根据用户历史行为，动态生成大白话推荐理由"""
    history_templates = [
        "💡 既然您之前学过《<b>{h}</b>》，那这门《<b>{c}</b>》刚好能帮您把知识串联起来，强烈推荐！",
        "💡 《<b>{h}</b>》和这门《<b>{c}</b>》简直是学习路上的黄金搭档，趁热打铁拿下它吧！",
        "💡 看您之前对《<b>{h}</b>》挺感兴趣的，这门《<b>{c}</b>》非常对口，很适合作为进阶课。",
        "💡 学完《<b>{h}</b>》觉得不过瘾？这门《<b>{c}</b>》绝对能让您的技能再上一个台阶。"
    ]
    cold_templates = [
        "💡 和您兴趣相投的同学们都在刷这门《<b>{c}</b>》，跟着大家学准没错！",
        "💡 想在这个方向快速提升？这门《<b>{c}</b>》是平台里公认的口碑好课。",
        "💡 为您量身定制：这门《<b>{c}</b>》的知识点，非常契合您现在最需要的技能扩展。",
        "💡 很多人看了这门《<b>{c}</b>》都说干货满满，也许能给您的职业发展带来新启发。",
        "💡 盲猜您会喜欢这门《<b>{c}</b>》，内容通俗易懂，作为新领域的敲门砖再好不过了。"
    ]

    if len(history_items) > 0:
        history_int_id = random.choice(history_items)
        try:
            history_str_id = id2item[history_int_id]
            history_name = courses_df[courses_df['course_id'] == history_str_id].iloc[0]['name']
            return random.choice(history_templates).format(h=history_name, c=course_name)
        except Exception:
            return random.choice(cold_templates).format(c=course_name)
    else:
        return random.choice(cold_templates).format(c=course_name)


def get_cold_start_recommendations(tags, courses_df):
    """新用户的冷启动匹配逻辑"""
    mask = courses_df['name'].str.contains('|'.join(tags), case=False, na=False)
    cold_start_courses = courses_df[mask].head(10)

    if cold_start_courses.empty:
        return courses_df.head(10), True  # 返回热门数据和降级标志
    return cold_start_courses, False