import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from utils.data_processor import DataProcessor
from utils.visualization import Visualizer

def shot_type_page(data_processor, visualizer):
    """
    进攻方式分析页面
    
    参数:
        data_processor: 数据处理器实例
        visualizer: 可视化器实例
    """
    st.title("进攻方式分析")
    
    # 确保数据已加载和预处理
    if data_processor.processed_data is None:
        if data_processor.data is None:
            data_processor.load_data()
        data_processor.preprocess_data()
    
    if data_processor.processed_data is not None:
        # 获取投篮类型数据
        shot_types = data_processor.get_shot_types()
        
        # 创建选项卡
        tab1, tab2, tab3 = st.tabs(["投篮类型分布", "投篮类型命中率", "投篮类型趋势"])
        
        with tab1:
            st.subheader("投篮类型分布")
            st.write("下图展示了科比最常用的投篮类型分布。")
            
            # 绘制投篮类型分布饼图
            fig = visualizer.plot_shot_type_distribution(shot_types)
            st.plotly_chart(fig)
            
            # 添加解释
            st.write("""
            从饼图可以看出，科比最常用的投篮类型包括：
            1. Jump Shot（跳投）：这是科比的标志性进攻方式，占据了他大部分的投篮尝试。
            2. Fadeaway Jump Shot（后仰跳投）：这是科比最具代表性的技术动作之一，难以防守。
            3. Driving Layup Shot（突破上篮）：科比不仅是出色的中远距离投手，也善于突破上篮。
            
            这些数据反映了科比全面的进攻技术和多样化的得分手段。
            """)
        
        with tab2:
            st.subheader("不同投篮类型的命中率")
            
            # 计算每种投篮类型的命中率
            action_type_stats = shot_types.groupby('action_type').agg(
                shots=('shot_made_flag', 'count'),
                made=('shot_made_flag', 'sum')
            ).reset_index()
            
            # 计算命中率
            action_type_stats['accuracy'] = action_type_stats['made'] / action_type_stats['shots'] * 100
            
            # 只保留至少有10次投篮尝试的类型
            action_type_stats = action_type_stats[action_type_stats['shots'] >= 10]
            
            # 按命中率排序
            action_type_stats = action_type_stats.sort_values('accuracy', ascending=False)
            
            # 创建条形图
            fig = px.bar(
                action_type_stats.head(15),  # 只显示前15种
                x='action_type',
                y='accuracy',
                color='shots',
                color_continuous_scale='Viridis',
                labels={
                    'action_type': '投篮类型',
                    'accuracy': '命中率 (%)',
                    'shots': '投篮次数'
                },
                title='科比不同投篮类型的命中率（前15种）'
            )
            
            # 更新布局
            fig.update_layout(
                xaxis_title='投篮类型',
                yaxis_title='命中率 (%)',
                coloraxis_colorbar_title='投篮次数',
                xaxis={'categoryorder': 'total descending'}
            )
            
            st.plotly_chart(fig)
            
            # 添加解释
            st.write("""
            从图中可以看出：
            1. Dunk Shot（扣篮）和Layup Shot（上篮）等近距离投篮的命中率最高，这是合理的。
            2. Jump Shot（跳投）虽然命中率不如近距离投篮高，但因为使用频率最高，是科比的主要得分手段。
            3. Fadeaway Jump Shot（后仰跳投）虽然是高难度动作，但科比的命中率相对较高，展示了他的技术精湛。
            """)
            
            # 添加投篮类型筛选器
            st.subheader("投篮类型详细分析")
            
            # 创建投篮类型选择器
            selected_shot_type = st.selectbox(
                "选择要分析的投篮类型:",
                options=action_type_stats['action_type'].unique()
            )
            
            if selected_shot_type:
                # 筛选选定的投篮类型数据
                selected_data = shot_types[shot_types['action_type'] == selected_shot_type]
                
                # 显示基本统计信息
                total = len(selected_data)
                made = selected_data['shot_made_flag'].sum()
                accuracy = made / total * 100 if total > 0 else 0
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("总投篮次数", f"{total:,}")
                with col2:
                    st.metric("命中次数", f"{made:,}")
                with col3:
                    st.metric("命中率", f"{accuracy:.2f}%")
                
                # 按区域分析该投篮类型
                zone_stats = selected_data.groupby('shot_zone_basic').agg(
                    shots=('shot_made_flag', 'count'),
                    made=('shot_made_flag', 'sum')
                ).reset_index()
                
                zone_stats['accuracy'] = zone_stats['made'] / zone_stats['shots'] * 100
                
                # 创建条形图
                fig = px.bar(
                    zone_stats,
                    x='shot_zone_basic',
                    y='shots',
                    color='accuracy',
                    color_continuous_scale='RdYlGn',
                    labels={
                        'shot_zone_basic': '投篮区域',
                        'shots': '投篮次数',
                        'accuracy': '命中率 (%)'
                    },
                    title=f'{selected_shot_type} 在不同区域的分布和命中率'
                )
                
                st.plotly_chart(fig)
        
        with tab3:
            st.subheader("投篮类型随时间的变化")
            
            # 确保数据中有赛季信息
            if 'season' in shot_types.columns:
                # 直接使用shot_types中的season列
                # 计算每个赛季的投篮类型分布
                season_shot_type = shot_types.groupby(['season', 'combined_shot_type']).size().reset_index(name='count')
                
                # 计算每个赛季的总投篮次数
                season_total = season_shot_type.groupby('season')['count'].sum().reset_index(name='total')
                
                # 合并数据
                season_shot_type = pd.merge(season_shot_type, season_total, on='season', how='left')
                
                # 计算百分比
                season_shot_type['percentage'] = season_shot_type['count'] / season_shot_type['total'] * 100
                
                # 创建堆叠条形图
                fig = px.bar(
                    season_shot_type,
                    x='season',
                    y='percentage',
                    color='combined_shot_type',
                    labels={
                        'season': '赛季',
                        'percentage': '百分比 (%)',
                        'combined_shot_type': '投篮类型'
                    },
                    title='科比投篮类型随赛季的变化'
                )
                
                # 更新布局
                fig.update_layout(
                    xaxis_title='赛季',
                    yaxis_title='百分比 (%)',
                    legend_title='投篮类型',
                    barmode='stack'
                )
                
                st.plotly_chart(fig)
                
                # 添加解释
                st.write("""
                从图中可以看出科比的投篮类型随着职业生涯的发展有所变化：
                1. 早期赛季，科比更多依赖于爆发力和运动能力，突破上篮和扣篮的比例较高。
                2. 随着年龄增长和经验积累，中距离跳投的比例逐渐增加，这反映了他技术的成熟和打法的变化。
                3. 职业生涯后期，三分球的比例有所增加，这可能是为了适应体能下降和联盟打法的变化。
                
                这种变化反映了科比作为一名伟大球员，能够随着年龄和身体状况的变化不断调整自己的打法。
                """)
            else:
                st.warning("数据中缺少赛季信息，无法分析投篮类型的时间趋势。")
    else:
        st.error("数据处理失败！请返回数据概览页面执行数据预处理。") 