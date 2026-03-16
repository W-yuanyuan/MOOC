import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
import os


def generate_course_embeddings(courses_csv, output_pt_path):
    """
    严格基于 Coursera_courses.csv，提取课程名称的语义向量。
    """
    print("🚀 开始加载本地 LLM 向量模型...")
    # 使用轻量级开源中文向量模型
    model_name = 'shibing624/text2vec-base-chinese'
    model = SentenceTransformer(model_name)
    print("✅ 模型加载完毕！")

    print(f"📄 正在读取课程数据: {courses_csv}")
    df = pd.read_csv(courses_csv)

    # 💡 安全机制：打印出真实的列名，帮你核对
    print(f"🔍 当前数据表的列名有: {list(df.columns)}")

    # ⚠️ 核心配置区：适配 Coursera 数据集的标准字段
    # 通常这个 Kaggle 数据集里，课程名叫做 'name'，课程ID叫做 'course_id'
    # 如果你的控制台打印出来的列名不一样（比如叫 'course_title'），请在这里修改！
    course_name_col = 'name'
    course_id_col = 'course_id'

    # 拼接 Prompt 前缀强化语义
    df['full_text'] = "课程名称：" + df[course_name_col].astype(str)

    texts_to_encode = df['full_text'].tolist()
    course_ids = df[course_id_col].tolist()

    print(f"🧠 正在为 {len(texts_to_encode)} 门课程提取高维语义向量...")
    # 提取向量 (默认输出 768 维)
    embeddings = model.encode(texts_to_encode, show_progress_bar=True)

    # 建立 Course ID 到 向量 的映射字典
    course_emb_dict = {}
    for cid, emb in zip(course_ids, embeddings):
        course_emb_dict[str(cid)] = torch.tensor(emb, dtype=torch.float32)

    # 持久化保存到本地硬盘
    os.makedirs(os.path.dirname(output_pt_path), exist_ok=True)
    torch.save(course_emb_dict, output_pt_path)

    print(f"🎉 提取完成！静态语义向量已保存至: {output_pt_path}")


if __name__ == "__main__":
    # 严格使用你指定的数据集名字 (请确保这个 csv 和你的 python 脚本在同一个大文件夹下)
    COURSES_FILE = "./data/Coursera_courses.csv"
    OUTPUT_PT = "./data/course_embeddings.pt"

    generate_course_embeddings(COURSES_FILE, OUTPUT_PT)