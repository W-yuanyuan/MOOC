# app.py
import streamlit as st
from recommender import (
    load_system_environment,
    get_ncf_recommendations,
    generate_dynamic_reason,
    get_cold_start_recommendations
)

# ================= 1. 全局配置与状态机 =================
st.set_page_config(page_title="MOOC 智能推荐系统", page_icon="🎓", layout="wide")

if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'user_type' not in st.session_state:
    st.session_state.user_type = None
if 'user_id' not in st.session_state:
    st.session_state.user_id = None
if 'new_user_tags' not in st.session_state:
    st.session_state.new_user_tags = []

# ================= 2. 唤醒推荐引擎 =================
with st.spinner("🚀 正在启动 AI 推荐引擎及知识图谱..."):
    model, courses_df, unique_items, id2item, course_embeddings, user_history = load_system_environment()

# ================= 3. UI 路由 1：登录 / 注册页面 =================
if not st.session_state.logged_in:
    st.title("👋 欢迎来到极客 MOOC 平台")
    st.markdown("请选择您的身份进入系统：")

    tab1, tab2 = st.tabs(["🔑 老用户登录", "✨ 新用户注册 (冷启动体验)"])

    with tab1:
        st.subheader("账号登录")
        login_id = st.number_input("请输入您的专属 User ID (范围: 0 - 287807)", min_value=0, max_value=287807, value=42,
                                   step=1)
        if st.button("一键登录", type="primary"):
            st.session_state.logged_in = True
            st.session_state.user_type = 'old'
            st.session_state.user_id = login_id
            st.rerun()

    with tab2:
        st.subheader("定制您的专属学习路径")
        st.info("💡 解决冷启动难题：告诉我们您的兴趣，AI 将为您精准分发知识！")
        selected_tags = st.multiselect(
            "您目前最想提升哪些领域的技能？（可多选）",
            ["Python", "Machine Learning", "Data Science", "Business", "Marketing", "Leadership", "Health", "Art",
             "Deep Learning"]
        )
        if st.button("开启学习之旅", type="primary"):
            if not selected_tags:
                st.warning("请至少选择一个兴趣标签哦！")
            else:
                st.session_state.logged_in = True
                st.session_state.user_type = 'new'
                st.session_state.new_user_tags = selected_tags
                st.rerun()

# ================= 4. UI 路由 2：推荐结果主页面 =================
else:
    col_logo, col_logout = st.columns([9, 1])
    with col_logo:
        st.title("🎯 为您精选的课程")
    with col_logout:
        if st.button("退出登录"):
            st.session_state.logged_in = False
            st.rerun()

    st.divider()

    # --- 场景 A：老用户卡片渲染 ---
    if st.session_state.user_type == 'old':
        uid = st.session_state.user_id

        with st.spinner("🧠 神经网络正在进行高维矩阵并行计算..."):
            # 【调用后端 API】
            top_scores, top_indices = get_ncf_recommendations(uid, model, unique_items, id2item, course_embeddings)
            history_items = user_history.get(uid, [])

            cols = st.columns(3)
            for i, idx in enumerate(top_indices.tolist()):
                raw_item_id = id2item[idx]
                score = top_scores[i].item()
                course_info = courses_df[courses_df['course_id'] == raw_item_id].iloc[0]
                course_name = course_info['name']

                # 【调用后端 API】生成理由
                reason = generate_dynamic_reason(history_items, id2item, courses_df, course_name)

                with cols[i % 3]:
                    st.image(f"https://picsum.photos/seed/{raw_item_id}/600/300", use_container_width=True)

                    st.markdown(f"""
                    <div style="display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2;overflow:hidden;text-overflow:ellipsis;height:3.2em;font-weight:600;font-size:1.1rem;margin-bottom:0.5rem;line-height:1.6em;">
                        {course_name}
                    </div>
                    """, unsafe_allow_html=True)

                    st.caption(f"🚀 AI 匹配得分: {score:.2f}")

                    st.markdown(f"""
                    <div style="background-color:rgba(39,174,96,0.1);border-left:4px solid #27ae60;padding:8px 12px;border-radius:4px;margin-bottom:15px;">
                        <div style="display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2;overflow:hidden;text-overflow:ellipsis;height:2.8em;line-height:1.4em;font-size:0.85rem;color:#1e4620;">
                            {reason}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    st.button("立即学习", key=f"btn_old_{i}")
                    st.write("---")

    # --- 场景 B：新用户冷启动渲染 ---
    elif st.session_state.user_type == 'new':
        tags = st.session_state.new_user_tags
        st.success(f"🌟 作为新用户，系统已根据您的兴趣【{', '.join(tags)}】启动了冷启动分发策略！")

        # 【调用后端 API】
        cold_start_courses, is_fallback = get_cold_start_recommendations(tags, courses_df)

        if is_fallback:
            st.warning("抱歉，暂时没有找到完全匹配的特定课程，为您推荐以下大盘热门课程：")

        cols = st.columns(3)
        for i, (_, course_info) in enumerate(cold_start_courses.iterrows()):
            raw_item_id = course_info['course_id']
            course_name = course_info['name']

            with cols[i % 3]:
                st.image(f"https://picsum.photos/seed/{raw_item_id}/600/300", use_container_width=True)

                st.markdown(f"""
                <div style="display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2;overflow:hidden;text-overflow:ellipsis;height:3.2em;font-weight:600;font-size:1.1rem;margin-bottom:0.5rem;line-height:1.6em;">
                    {course_name}
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div style="background-color:rgba(52,152,219,0.1);border-left:4px solid #3498db;padding:8px 12px;border-radius:4px;margin-bottom:15px;">
                    <div style="display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2;overflow:hidden;text-overflow:ellipsis;height:2.8em;line-height:1.4em;font-size:0.85rem;color:#0b4a78;">
                        💡 智能推荐理由：这门《<b>{course_name}</b>》完美命中了您填写的兴趣标签。
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.button("立即学习", key=f"btn_new_{i}")
                st.write("---")