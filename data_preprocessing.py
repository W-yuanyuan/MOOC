import pandas as pd
import numpy as np
import random
from tqdm import tqdm
import os


def process_and_sample_data(courses_csv, reviews_csv, output_dir):
    """
    严格基于 Coursera_courses 和 Coursera_reviews 生成 1:4 负采样训练集
    """
    print("🚀 第一步：读取原始数据集...")
    # 严格使用你约定的文件名
    courses_df = pd.read_csv(courses_csv)
    reviews_df = pd.read_csv(reviews_csv)

    # 假设 reviews 表里用户列叫 'reviewers'，课程列叫 'course_id' (请根据实际情况微调字段名)
    user_col = 'reviewers'
    item_col = 'course_id'

    # 去重：只要用户评过论，哪怕评了10次，我们也只算1次正向交互 (隐式反馈 1)
    interactions = reviews_df[[user_col, item_col]].drop_duplicates()

    print(f"📊 原始交互数量: {len(interactions)}")

    print("\n🏷️ 第二步：为 PyTorch 构建连续整数 ID 映射字典...")
    # 获取所有全局唯一的 User 和 Course
    unique_users = interactions[user_col].unique()
    # 注意：全局课程池必须以 courses_df 为准，包含那些没人评过论的冷门课！
    unique_items = courses_df[item_col].unique()

    # 构建映射字典 (String -> Integer 0~N-1)
    user2id = {user: idx for idx, user in enumerate(unique_users)}
    item2id = {item: idx for idx, item in enumerate(unique_items)}

    print(f"👥 独立用户数: {len(user2id)} | 📚 独立课程数: {len(item2id)}")

    # 把原始的字符串 ID 替换成我们要的连续整数 ID
    interactions['user_id'] = interactions[user_col].map(user2id)
    interactions['item_id'] = interactions[item_col].map(item2id)
    # 打上正样本标签：1
    interactions['label'] = 1

    print("\n🎲 第三步：开始执行核心的 1:4 随机负采样 (Negative Sampling)...")
    # 提前把所有的 item_id 变成一个集合，方便做集合减法
    all_items_set = set(item2id.values())

    # 按用户分组，看看每个用户都看过了哪些课
    user_interacted_items = interactions.groupby('user_id')['item_id'].apply(set).to_dict()

    negative_samples = []
    # 核心采样比例
    negative_ratio = 4

    # 遍历每一个用户，为他们捏造没看过的“假数据 (0)”
    for user_id, pos_items in tqdm(user_interacted_items.items(), desc="负采样进度"):
        # 该用户真正看过的课的数量
        num_pos = len(pos_items)
        # 我们需要捏造的负样本数量：正样本的 4 倍
        num_neg_needed = num_pos * negative_ratio

        # 该用户【没看过】的课程池 = 所有课程 - 他看过的课程
        unobserved_items = list(all_items_set - pos_items)

        # 安全校验：如果没看过的课不够抽了（比如他是个超级学霸，几乎看完了所有课），就全拿出来
        if num_neg_needed > len(unobserved_items):
            sampled_neg_items = unobserved_items
        else:
            # 闭着眼睛随机抽
            sampled_neg_items = random.sample(unobserved_items, num_neg_needed)

        # 将抽出来的负样本加入列表，打上标签 0
        for neg_item in sampled_neg_items:
            negative_samples.append({'user_id': user_id, 'item_id': neg_item, 'label': 0})

    # 把正样本和负样本拼接到一起！
    neg_df = pd.DataFrame(negative_samples)
    final_dataset = pd.concat([interactions[['user_id', 'item_id', 'label']], neg_df], ignore_index=True)

    # 彻底打乱顺序 (Shuffle)，防止神经网络因为顺序规律作弊
    final_dataset = final_dataset.sample(frac=1.0, random_state=42).reset_index(drop=True)

    print(f"\n✅ 第四步：数据集构造完成！总样本数: {len(final_dataset)}")
    print(f"📈 正负样本比例检验:\n{final_dataset['label'].value_counts(normalize=True)}")

    # 保存最终的训练数据
    os.makedirs(output_dir, exist_ok=True)
    output_csv = os.path.join(output_dir, "train_dataset.csv")
    final_dataset.to_csv(output_csv, index=False)
    print(f"💾 最终用于 PyTorch 训练的数据已保存至: {output_csv}")


if __name__ == "__main__":
    # 配置你的本地文件路径 (如果 CSV 和代码在同级目录，直接写名字)
    COURSES_FILE = "./data/Coursera_courses.csv"
    REVIEWS_FILE = "./data/Coursera_reviews.csv"
    OUTPUT_FOLDER = "./data/"

    # 为了保证每次负采样的结果一致，固定随机种子 (非常好的工程习惯！)
    random.seed(42)

    process_and_sample_data(COURSES_FILE, REVIEWS_FILE, OUTPUT_FOLDER)