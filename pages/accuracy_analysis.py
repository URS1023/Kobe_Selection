import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from utils.data_processor import DataProcessor
from utils.visualization import Visualizer

def accuracy_analysis_page(data_processor, visualizer):
    """
    投篮命中率分析页面
    
    参数:
        data_processor: 数据处理器实例
        visualizer: 可视化器实例
    """
    st.title("投篮命中率分析")
    
    # 确保数据已加载和预处理
    if data_processor.processed_data is None:
        if data_processor.data is None:
            data_processor.load_data()
        data_processor.preprocess_data()
    
    if data_processor.processed_data is not None:
        # 获取命中率分析数据
        accuracy_data = data_processor.get_accuracy_data()
        
        # 创建选项卡
        tab1, tab2, tab3, tab4 = st.tabs(["时间分析", "对手分析", "赛季趋势", "关键时刻表现"])
        
        with tab1:
            st.subheader("不同比赛阶段的命中率")
            st.write("下图展示了科比在比赛不同阶段（节数）的投篮命中率。")
            
            # 绘制比赛阶段命中率图
            fig = visualizer.plot_accuracy_by_period(accuracy_data)
            st.plotly_chart(fig)
            
            # 添加解释
            st.write("""
            从图中可以看出：
            1. 科比在比赛的不同阶段表现出不同的命中率。
            2. 一般来说，随着比赛的进行，球员可能会因为体力消耗而导致命中率下降。
            3. 但科比在第四节的表现通常很出色，这反映了他在关键时刻的心理素质和专注度。
            """)
            
            # 分析比赛剩余时间与命中率的关系
            st.subheader("比赛剩余时间与命中率的关系")
            
            # 创建剩余时间区间
            accuracy_data['time_bin'] = pd.cut(
                accuracy_data['remaining_time'],
                bins=[0, 60, 120, 180, 240, 300, 360, 420, 480, 540, 600, 660, 720],
                labels=['0-1', '1-2', '2-3', '3-4', '4-5', '5-6', '6-7', '7-8', '8-9', '9-10', '10-11', '11-12']
            )
            
            # 计算每个时间区间的命中率
            time_stats = accuracy_data.groupby('time_bin').agg(
                shots=('shot_made_flag', 'count'),
                made=('shot_made_flag', 'sum')
            ).reset_index()
            
            time_stats['accuracy'] = time_stats['made'] / time_stats['shots'] * 100
            
            # 创建线图
            fig = px.line(
                time_stats,
                x='time_bin',
                y='accuracy',
                markers=True,
                labels={
                    'time_bin': '剩余时间（分钟）',
                    'accuracy': '命中率 (%)'
                },
                title='科比在不同剩余时间的投篮命中率'
            )
            
            # 添加投篮次数的条形图
            fig.add_bar(
                x=time_stats['time_bin'],
                y=time_stats['shots'],
                name='投篮次数',
                yaxis='y2',
                opacity=0.3
            )
            
            # 更新布局
            fig.update_layout(
                xaxis_title='剩余时间（分钟）',
                yaxis_title='命中率 (%)',
                yaxis2=dict(
                    title='投篮次数',
                    overlaying='y',
                    side='right'
                ),
                legend=dict(
                    orientation='h',
                    yanchor='bottom',
                    y=1.02,
                    xanchor='right',
                    x=1
                )
            )
            
            st.plotly_chart(fig)
            
            # 添加解释
            st.write("""
            从图中可以看出：
            1. 科比在比赛最后1分钟内的投篮次数明显增加，这表明他经常在关键时刻承担球队的进攻重任。
            2. 在比赛最后1-2分钟，命中率有所下降，这可能是因为防守强度增加和压力增大。
            3. 在比赛中段（4-8分钟），科比的命中率相对稳定，这是他发挥正常水平的阶段。
            """)
        
        with tab2:
            st.subheader("对阵不同对手的命中率")
            
            # 计算对阵每个对手的命中率
            opponent_stats = accuracy_data.groupby('opponent').agg(
                shots=('shot_made_flag', 'count'),
                made=('shot_made_flag', 'sum')
            ).reset_index()
            
            opponent_stats['accuracy'] = opponent_stats['made'] / opponent_stats['shots'] * 100
            
            # 只保留至少有50次投篮的对手
            opponent_stats = opponent_stats[opponent_stats['shots'] >= 50]
            
            # 按命中率排序
            opponent_stats = opponent_stats.sort_values('accuracy', ascending=False)
            
            # 创建条形图
            fig = px.bar(
                opponent_stats,
                x='opponent',
                y='accuracy',
                color='shots',
                color_continuous_scale='Viridis',
                labels={
                    'opponent': '对手',
                    'accuracy': '命中率 (%)',
                    'shots': '投篮次数'
                },
                title='科比对阵不同对手的投篮命中率'
            )
            
            # 更新布局
            fig.update_layout(
                xaxis_title='对手',
                yaxis_title='命中率 (%)',
                coloraxis_colorbar_title='投篮次数',
                xaxis={'categoryorder': 'total descending'}
            )
            
            st.plotly_chart(fig)
            
            # 添加解释
            st.write("""
            从图中可以看出：
            1. 科比对阵不同对手的命中率存在明显差异。
            2. 对某些球队，科比的命中率明显高于平均水平，这可能与这些球队的防守策略或科比个人偏好有关。
            3. 投篮次数（用颜色表示）也反映了科比在对阵不同对手时的进攻积极性。
            """)
            
            # 添加对手筛选器
            st.subheader("对手详细分析")
            
            # 创建对手选择器
            selected_opponent = st.selectbox(
                "选择要分析的对手:",
                options=opponent_stats['opponent'].unique()
            )
            
            if selected_opponent:
                # 筛选选定对手的数据
                selected_data = accuracy_data[accuracy_data['opponent'] == selected_opponent]
                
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
                
                # 按区域分析对阵该对手的表现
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
                    title=f'科比对阵 {selected_opponent} 在不同区域的表现'
                )
                
                st.plotly_chart(fig)
        
        with tab3:
            st.subheader("历年投篮命中率趋势")
            
            # 绘制赛季命中率趋势图
            fig = visualizer.plot_accuracy_trend_by_season(accuracy_data)
            st.plotly_chart(fig)
            
            # 添加解释
            st.write("""
            从图中可以看出科比的投篮命中率随着职业生涯的发展有所变化：
            1. 职业生涯早期，命中率相对较低，这是正常的，因为年轻球员需要时间适应NBA的比赛节奏和强度。
            2. 在巅峰时期（约2005-2010年），科比的命中率达到了职业生涯的高点，这也是他获得MVP和带领湖人夺冠的时期。
            3. 职业生涯后期，随着年龄增长和伤病影响，命中率有所下降，这是正常的生理现象。
            4. 投篮次数（用柱状图表示）也反映了科比在不同赛季的角色变化，从最初的替补到后来的球队核心。
            """)
            
            # 分析常规赛vs季后赛的命中率
            if 'playoffs' in accuracy_data.columns:
                st.subheader("常规赛vs季后赛命中率对比")
                
                # 计算常规赛和季后赛的命中率
                playoffs_stats = accuracy_data.groupby('playoffs').agg(
                    shots=('shot_made_flag', 'count'),
                    made=('shot_made_flag', 'sum')
                ).reset_index()
                
                playoffs_stats['accuracy'] = playoffs_stats['made'] / playoffs_stats['shots'] * 100
                
                # 添加标签
                playoffs_stats['game_type'] = playoffs_stats['playoffs'].map({0: '常规赛', 1: '季后赛'})
                
                # 创建条形图
                fig = px.bar(
                    playoffs_stats,
                    x='game_type',
                    y='accuracy',
                    color='game_type',
                    text=playoffs_stats['accuracy'].round(2).astype(str) + '%',
                    labels={
                        'game_type': '比赛类型',
                        'accuracy': '命中率 (%)'
                    },
                    title='科比在常规赛vs季后赛的命中率对比'
                )
                
                # 更新布局
                fig.update_layout(
                    xaxis_title='比赛类型',
                    yaxis_title='命中率 (%)',
                    showlegend=False
                )
                
                st.plotly_chart(fig)
                
                # 添加解释
                st.write("""
                从图中可以看出：
                1. 科比在季后赛和常规赛的命中率存在差异。
                2. 季后赛的防守强度通常更高，这可能影响球员的命中率。
                3. 科比作为一名大赛型球员，在季后赛中的表现尤为关键。
                """)
            
        with tab4:
            st.subheader("关键时刻表现")
            
            # 绘制关键时刻表现对比图
            fig = visualizer.plot_clutch_performance(accuracy_data)
            st.plotly_chart(fig)
            
            # 添加解释
            st.write("""
            从图中可以看出科比在关键时刻（比赛最后2分钟）的表现：
            1. 关键时刻的命中率与常规时刻相比有所差异。
            2. 这反映了科比在压力下的表现能力，也是评价一名球员心理素质的重要指标。
            3. 科比被称为"黑曼巴"，以关键时刻的冷静和杀手本能著称。
            """)
            
            # 分析关键时刻的投篮类型
            st.subheader("关键时刻的投篮选择")
            
            # 获取投篮类型数据
            shot_types_data = data_processor.get_shot_types()
            
            # 合并投篮类型数据
            if 'shot_id' in accuracy_data.columns and 'shot_id' in shot_types_data.columns:
                clutch_shot_types = pd.merge(
                    accuracy_data[['shot_id', 'is_clutch', 'shot_made_flag']],
                    shot_types_data[['shot_id', 'action_type', 'shot_zone_basic']],
                    on='shot_id',
                    how='left'
                )
                
                # 分析关键时刻vs非关键时刻的投篮类型分布
                clutch_type_stats = clutch_shot_types.groupby(['is_clutch', 'action_type']).size().reset_index(name='count')
                
                # 计算每个时刻类型的总投篮次数
                clutch_total = clutch_type_stats.groupby('is_clutch')['count'].sum().reset_index(name='total')
                
                # 合并数据
                clutch_type_stats = pd.merge(clutch_type_stats, clutch_total, on='is_clutch', how='left')
                
                # 计算百分比
                clutch_type_stats['percentage'] = clutch_type_stats['count'] / clutch_type_stats['total'] * 100
                
                # 只保留前5种最常用的投篮类型
                top_types = clutch_shot_types['action_type'].value_counts().head(5).index.tolist()
                clutch_type_stats = clutch_type_stats[clutch_type_stats['action_type'].isin(top_types)]
                
                # 添加时刻标签
                clutch_type_stats['time_label'] = clutch_type_stats['is_clutch'].map({0: '常规时刻', 1: '关键时刻'})
                
                # 创建分组条形图
                fig = px.bar(
                    clutch_type_stats,
                    x='action_type',
                    y='percentage',
                    color='time_label',
                    barmode='group',
                    labels={
                        'action_type': '投篮类型',
                        'percentage': '百分比 (%)',
                        'time_label': '比赛时刻'
                    },
                    title='科比在关键时刻vs常规时刻的投篮类型选择'
                )
                
                # 更新布局
                fig.update_layout(
                    xaxis_title='投篮类型',
                    yaxis_title='百分比 (%)',
                    legend_title='比赛时刻'
                )
                
                st.plotly_chart(fig)
                
                # 添加解释
                st.write("""
                从图中可以看出：
                1. 科比在关键时刻和常规时刻的投篮类型选择存在差异。
                2. 在关键时刻，科比更倾向于选择他最有把握的投篮类型，如标志性的后仰跳投。
                3. 这种选择反映了科比在压力下的决策偏好，以及他对自己特定技术动作的信心。
                """)
    else:
        st.error("数据处理失败！请返回数据概览页面执行数据预处理。") 