import streamlit as st
import os
from utils.data_processor import DataProcessor
from utils.visualization import Visualizer
from pages.login import login_register_page, logout
from pages.data_overview import data_overview_page
from pages.shot_position import shot_position_page
from pages.shot_type import shot_type_page
from pages.accuracy_analysis import accuracy_analysis_page
from pages.prediction import prediction_page

# 设置页面配置
st.set_page_config(
    page_title="科比投篮数据分析系统",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 初始化会话状态
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False

if 'current_page' not in st.session_state:
    st.session_state.current_page = "登录注册"

if 'user_role' not in st.session_state:
    st.session_state.user_role = None

# 数据文件路径
DATA_PATH = "data.csv"

# 主函数
def main():
    # 创建数据处理器和可视化器实例
    data_processor = DataProcessor(DATA_PATH)
    visualizer = Visualizer()
    
    # 主内容区域
    if not st.session_state.logged_in:
        # 在登录注册页面隐藏侧边栏
        st.markdown(
            """
            <style>
            [data-testid="stSidebar"] {
                display: none;
            }
            </style>
            """,
            unsafe_allow_html=True
        )
        # 显示登录注册页面
        login_register_page()
    else:
        # 侧边栏
        with st.sidebar:
            st.title("科比投篮数据分析")
            
            # 显示登录状态和用户信息
            st.success(f"已登录: {st.session_state.username}")
            if st.session_state.user_role == "admin":
                st.info("管理员账号")
            
            # 导航菜单
            st.subheader("导航菜单")
            
            # 页面选择
            pages = {
                "数据概览": "数据概览",
                "投篮位置分析": "投篮位置分析",
                "进攻方式分析": "进攻方式分析",
                "投篮命中率分析": "投篮命中率分析",
                "投篮命中率预测": "投篮命中率预测"
            }
            
            selected_page = st.radio("选择页面", list(pages.keys()))
            st.session_state.current_page = pages[selected_page]
            
            # 退出登录按钮
            if st.button("退出登录"):
                logout()
        
        # 根据选择的页面显示相应内容
        if st.session_state.current_page == "数据概览":
            data_overview_page(data_processor)
        elif st.session_state.current_page == "投篮位置分析":
            shot_position_page(data_processor, visualizer)
        elif st.session_state.current_page == "进攻方式分析":
            shot_type_page(data_processor, visualizer)
        elif st.session_state.current_page == "投篮命中率分析":
            accuracy_analysis_page(data_processor, visualizer)
        elif st.session_state.current_page == "投篮命中率预测":
            prediction_page(data_processor)

# 运行应用程序
if __name__ == "__main__":
    main() 