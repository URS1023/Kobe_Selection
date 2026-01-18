import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from utils.data_processor import DataProcessor
from utils.visualization import Visualizer

def shot_position_page(data_processor, visualizer):
    """
    投篮位置分析页面
    
    参数:
        data_processor: 数据处理器实例
        visualizer: 可视化器实例
    """
    st.title("投篮位置分析")
    
    # 确保数据已加载和预处理
    if data_processor.processed_data is None:
        if data_processor.data is None:
            data_processor.load_data()
        data_processor.preprocess_data()
    
    if data_processor.processed_data is not None:
        # 获取投篮坐标数据
        shot_data = data_processor.get_shot_coordinates()
        
        # 创建选项卡
        tab1, tab2, tab3, tab4 = st.tabs(["投篮位置分布", "投篮热力图", "区域命中率", "距离分析"])
        
        with tab1:
            st.subheader("投篮位置分布")
            st.write("下图展示了科比在球场上的投篮位置分布，绿色点表示命中，红色点表示未命中。")
            
            # 绘制投篮位置分布图
            fig = visualizer.plot_shot_chart(shot_data)
            st.pyplot(fig)
            
            # 添加一些统计信息
            total_shots = len(shot_data)
            made_shots = shot_data['shot_made_flag'].sum()
            missed_shots = total_shots - made_shots
            accuracy = made_shots / total_shots * 100 if total_shots > 0 else 0
            
            # 显示统计信息
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("总投篮次数", f"{total_shots:,}")
            with col2:
                st.metric("命中次数", f"{made_shots:,}")
            with col3:
                st.metric("命中率", f"{accuracy:.2f}%")
        
        with tab2:
            st.subheader("投篮热力图")
            st.write("下图展示了科比投篮的热力分布，颜色越深表示在该区域投篮次数越多。")
            
            # 绘制投篮热力图
            fig = visualizer.plot_shot_heatmap(shot_data)
            st.pyplot(fig)
            
            # 添加解释
            st.write("""
            从热力图可以看出，科比在以下区域的投篮频率较高：
            1. 中距离跳投区域
            2. 三分线外的顶弧位置
            3. 篮下区域
            
            这反映了科比多样化的进攻方式和偏好的投篮位置。
            """)
        
        with tab3:
            st.subheader("不同区域的投篮命中率")
            st.write("下图展示了科比在不同区域的投篮命中率。")
            
            # 绘制区域命中率图
            fig = visualizer.plot_accuracy_by_zone(data_processor.get_shot_types())
            st.plotly_chart(fig)
            
            # 添加解释
            st.write("""
            从图中可以看出：
            1. 在篮下区域（Restricted Area），科比的命中率最高，这是合理的，因为这个区域距离篮筐最近。
            2. 中距离区域（Mid-Range）是科比的标志性投篮区域，他在这个区域有大量的投篮尝试。
            3. 三分线外的命中率相对较低，这符合一般的投篮规律，距离越远，命中率越低。
            """)
        
        with tab4:
            st.subheader("投篮距离分析")
            st.write("下图展示了科比在不同投篮距离下的命中率和投篮次数。")
            
            # 绘制距离分析图
            fig = visualizer.plot_accuracy_by_distance(data_processor.get_accuracy_data())
            st.plotly_chart(fig)
            
            # 添加解释
            st.write("""
            从图中可以看出：
            1. 随着投篮距离的增加，命中率总体呈下降趋势，这符合篮球的基本规律。
            2. 科比在0-5英尺范围内的命中率最高，这主要是上篮和扣篮等近距离投篮。
            3. 中距离（15-20英尺）是科比的高频投篮区域，虽然命中率不如近距离，但他在这个区域有大量的投篮尝试。
            4. 超远距离（30英尺以上）的投篮次数很少，且命中率较低，这些通常是比赛结束前的紧急投篮。
            """)
    else:
        st.error("数据处理失败！请返回数据概览页面执行数据预处理。") 