import pandas as pd

# 1. 加载数据 (指定相对路径)
course_path = 'data/Coursera_courses.csv'
review_path = 'data/Coursera_reviews.csv'

courses_df = pd.read_csv(course_path)
reviews_df = pd.read_csv(review_path)

# ==========================================
# 第一部分：查看“大模型的粮草”（课程特征）
# ==========================================
print("============ 1. 课程数据大盘 (Courses) ============")
print(f"平台总课程数量: {courses_df.shape[0]} 门")
print("\n前3行数据预览:")
print(courses_df.head(3))  # 如果你用的不是Jupyter，请把display换成print

# ==========================================
# 第二部分：查看“NCF裁判的训练场”（用户交互）
# ==========================================
print("\n============ 2. 交互数据大盘 (Reviews) ============")
print(f"总评价记录数: {reviews_df.shape[0]} 条")
print("\n前3行数据预览:")
print(reviews_df.head(3))

# ==========================================
# 第三部分：计算推荐系统核心指标（极其重要）
# ==========================================
print("\n============ 3. 推荐算法核心指标 ============")
unique_users = reviews_df['reviewers'].nunique()
unique_courses = reviews_df['course_id'].nunique()
total_interactions = len(reviews_df)

print(f"独立用户总数 (U): {unique_users}")
print(f"被评价过的课程数 (I): {unique_courses}")

# 计算数据稀疏度 (Sparsity) = 1 - (实际交互数 / 理论最大交互数)
sparsity = 1 - (total_interactions / (unique_users * unique_courses))
print(f"数据矩阵稀疏度 (Sparsity): {sparsity:.4%}")

print("\n用户的评分分布比例:")
# 看看大家是不是都喜欢打高分（这决定了我们后续怎么定义“正样本”）
rating_dist = reviews_df['rating'].value_counts(normalize=True).sort_index(ascending=False) * 100
for rating, percentage in rating_dist.items():
    print(f"{rating} 星: {percentage:.2f}%")