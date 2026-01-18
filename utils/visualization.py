import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import streamlit as st
from PIL import Image
import io

class Visualizer:
    """
    可视化类，负责生成各种数据可视化图表
    """
    
    def __init__(self):
        """
        初始化可视化器
        """
        # 设置可视化样式
        sns.set_style("whitegrid")
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
        plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    
    def plot_court(self, fig=None, color='black', lw=2, outer_lines=False):
        """
        绘制NBA球场
        
        参数:
            fig: matplotlib图形对象，如果为None则创建新的
            color: 线条颜色
            lw: 线宽
            outer_lines: 是否绘制外部边界线
            
        返回:
            matplotlib图形对象
        """
        if fig is None:
            fig, ax = plt.subplots(figsize=(12, 11))
        else:
            ax = fig.gca()
            
        # 篮球场尺寸（英尺）
        # NBA篮球场是94英尺长，50英尺宽
        court_width = 50
        court_length = 94
        
        # 绘制篮球场边界
        ax.plot([-court_width/2, court_width/2], [-court_length/2, -court_length/2], color=color, lw=lw)
        ax.plot([-court_width/2, court_width/2], [court_length/2, court_length/2], color=color, lw=lw)
        ax.plot([-court_width/2, -court_width/2], [-court_length/2, court_length/2], color=color, lw=lw)
        ax.plot([court_width/2, court_width/2], [-court_length/2, court_length/2], color=color, lw=lw)
        
        # 绘制篮筐和篮板
        basket_y = court_length/2 - 4  # 篮筐距离底线4英尺
        backboard_width = 6
        ax.plot([-backboard_width/2, backboard_width/2], [basket_y, basket_y], color=color, lw=lw)
        ax.scatter([0], [basket_y], color=color, s=100)  # 篮筐
        
        # 绘制三分线
        three_point_radius = 23.75  # 三分线半径
        three_point_side_y = court_length/2 - 14  # 三分线侧面距离底线14英尺
        
        # 绘制三分线弧
        three_point_arc = plt.Circle((0, basket_y), three_point_radius, fill=False, color=color, lw=lw)
        ax.add_artist(three_point_arc)
        
        # 绘制三分线侧面
        ax.plot([-three_point_radius, -three_point_radius], [-court_length/2, three_point_side_y], color=color, lw=lw)
        ax.plot([three_point_radius, three_point_radius], [-court_length/2, three_point_side_y], color=color, lw=lw)
        
        # 绘制罚球线和罚球区
        free_throw_line_y = court_length/2 - 19  # 罚球线距离底线19英尺
        free_throw_circle_radius = 6  # 罚球区半径
        
        ax.plot([-6, 6], [free_throw_line_y, free_throw_line_y], color=color, lw=lw)
        free_throw_circle = plt.Circle((0, free_throw_line_y), free_throw_circle_radius, fill=False, color=color, lw=lw)
        ax.add_artist(free_throw_circle)
        
        # 绘制禁区
        restricted_area_width = 16
        restricted_area_length = 19
        
        ax.plot([-restricted_area_width/2, restricted_area_width/2], 
                [court_length/2, court_length/2], color=color, lw=lw)
        ax.plot([-restricted_area_width/2, -restricted_area_width/2], 
                [court_length/2, court_length/2 - restricted_area_length], color=color, lw=lw)
        ax.plot([restricted_area_width/2, restricted_area_width/2], 
                [court_length/2, court_length/2 - restricted_area_length], color=color, lw=lw)
        ax.plot([-restricted_area_width/2, restricted_area_width/2], 
                [court_length/2 - restricted_area_length, court_length/2 - restricted_area_length], color=color, lw=lw)
        
        # 设置坐标轴范围和样式
        ax.set_xlim(-court_width/2 - 1, court_width/2 + 1)
        ax.set_ylim(-court_length/2 - 1, court_length/2 + 1)
        ax.set_aspect('equal')
        ax.set_axis_off()
        
        return fig
    
    def plot_shot_chart(self, shot_data):
        """
        绘制投篮位置热图
        
        参数:
            shot_data: 包含投篮位置和命中信息的DataFrame
            
        返回:
            matplotlib图形对象
        """
        # 创建图形
        fig, ax = plt.subplots(figsize=(12, 11))
        
        # 绘制球场
        self.plot_court(fig)
        
        # 分离命中和未命中的投篮
        made_shots = shot_data[shot_data['shot_made_flag'] == 1]
        missed_shots = shot_data[shot_data['shot_made_flag'] == 0]
        
        # 绘制命中的投篮（绿色）
        ax.scatter(made_shots['loc_x'], made_shots['loc_y'], c='green', alpha=0.7, s=30, label='命中')
        
        # 绘制未命中的投篮（红色）
        ax.scatter(missed_shots['loc_x'], missed_shots['loc_y'], c='red', alpha=0.7, s=30, label='未命中')
        
        # 添加图例
        ax.legend(loc='upper right', fontsize=12)
        
        # 设置标题
        ax.set_title('科比投篮位置分布图', fontsize=16)
        
        return fig
    
    def plot_shot_heatmap(self, shot_data):
        """
        绘制投篮热力图
        
        参数:
            shot_data: 包含投篮位置和命中信息的DataFrame
            
        返回:
            matplotlib图形对象
        """
        # 创建图形
        fig, ax = plt.subplots(figsize=(12, 11))
        
        # 绘制球场
        self.plot_court(fig)
        
        # 创建热力图
        sns.kdeplot(
            x=shot_data['loc_x'], 
            y=shot_data['loc_y'], 
            cmap='YlOrRd', 
            shade=True,
            shade_lowest=False,
            alpha=0.7,
            ax=ax
        )
        
        # 设置标题
        ax.set_title('科比投篮热力图', fontsize=16)
        
        return fig
    
    def plot_accuracy_by_zone(self, shot_data):
        """
        绘制不同区域的投篮命中率
        
        参数:
            shot_data: 包含投篮区域和命中信息的DataFrame
            
        返回:
            plotly图形对象
        """
        # 计算每个区域的投篮次数和命中率
        zone_stats = shot_data.groupby('shot_zone_basic').agg(
            shots=('shot_made_flag', 'count'),
            made=('shot_made_flag', 'sum')
        ).reset_index()
        
        # 计算命中率
        zone_stats['accuracy'] = zone_stats['made'] / zone_stats['shots'] * 100
        
        # 创建条形图
        fig = px.bar(
            zone_stats,
            x='shot_zone_basic',
            y='accuracy',
            color='shots',
            color_continuous_scale='Viridis',
            labels={
                'shot_zone_basic': '投篮区域',
                'accuracy': '命中率 (%)',
                'shots': '投篮次数'
            },
            title='科比在不同区域的投篮命中率'
        )
        
        # 更新布局
        fig.update_layout(
            xaxis_title='投篮区域',
            yaxis_title='命中率 (%)',
            coloraxis_colorbar_title='投篮次数'
        )
        
        return fig
    
    def plot_shot_type_distribution(self, shot_data):
        """
        绘制不同投篮类型的分布
        
        参数:
            shot_data: 包含投篮类型信息的DataFrame
            
        返回:
            plotly图形对象
        """
        # 计算每种投篮类型的次数
        shot_type_counts = shot_data['action_type'].value_counts().reset_index()
        shot_type_counts.columns = ['action_type', 'count']
        
        # 只保留前10种最常见的投篮类型
        top_shot_types = shot_type_counts.head(10)
        
        # 创建饼图
        fig = px.pie(
            top_shot_types,
            values='count',
            names='action_type',
            title='科比最常用的10种投篮类型',
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        
        # 更新布局
        fig.update_layout(
            legend_title='投篮类型'
        )
        
        return fig
    
    def plot_accuracy_by_distance(self, shot_data):
        """
        绘制不同距离的投篮命中率
        
        参数:
            shot_data: 包含投篮距离和命中信息的DataFrame
            
        返回:
            plotly图形对象
        """
        # 创建距离区间
        shot_data['distance_range'] = pd.cut(
            shot_data['shot_distance'],
            bins=[0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50],
            labels=['0-5', '5-10', '10-15', '15-20', '20-25', '25-30', '30-35', '35-40', '40-45', '45-50']
        )
        
        # 计算每个距离区间的投篮次数和命中率
        distance_stats = shot_data.groupby('distance_range').agg(
            shots=('shot_made_flag', 'count'),
            made=('shot_made_flag', 'sum')
        ).reset_index()
        
        # 计算命中率
        distance_stats['accuracy'] = distance_stats['made'] / distance_stats['shots'] * 100
        
        # 创建线图
        fig = px.line(
            distance_stats,
            x='distance_range',
            y='accuracy',
            markers=True,
            labels={
                'distance_range': '投篮距离 (英尺)',
                'accuracy': '命中率 (%)'
            },
            title='科比在不同距离的投篮命中率'
        )
        
        # 添加投篮次数的条形图
        fig.add_bar(
            x=distance_stats['distance_range'],
            y=distance_stats['shots'],
            name='投篮次数',
            yaxis='y2',
            opacity=0.3
        )
        
        # 更新布局，添加第二个y轴
        fig.update_layout(
            xaxis_title='投篮距离 (英尺)',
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
        
        return fig
    
    def plot_accuracy_by_period(self, shot_data):
        """
        绘制不同比赛阶段的投篮命中率
        
        参数:
            shot_data: 包含比赛阶段和命中信息的DataFrame
            
        返回:
            plotly图形对象
        """
        # 计算每个比赛阶段的投篮次数和命中率
        period_stats = shot_data.groupby('period').agg(
            shots=('shot_made_flag', 'count'),
            made=('shot_made_flag', 'sum')
        ).reset_index()
        
        # 计算命中率
        period_stats['accuracy'] = period_stats['made'] / period_stats['shots'] * 100
        
        # 创建条形图
        fig = px.bar(
            period_stats,
            x='period',
            y='accuracy',
            color='shots',
            color_continuous_scale='Viridis',
            labels={
                'period': '比赛阶段',
                'accuracy': '命中率 (%)',
                'shots': '投篮次数'
            },
            title='科比在不同比赛阶段的投篮命中率'
        )
        
        # 更新布局
        fig.update_layout(
            xaxis_title='比赛阶段',
            yaxis_title='命中率 (%)',
            coloraxis_colorbar_title='投篮次数',
            xaxis=dict(
                tickmode='linear',
                tick0=1,
                dtick=1
            )
        )
        
        return fig
    
    def plot_accuracy_trend_by_season(self, shot_data):
        """
        绘制不同赛季的投篮命中率趋势
        
        参数:
            shot_data: 包含赛季和命中信息的DataFrame
            
        返回:
            plotly图形对象
        """
        # 计算每个赛季的投篮次数和命中率
        season_stats = shot_data.groupby('season').agg(
            shots=('shot_made_flag', 'count'),
            made=('shot_made_flag', 'sum')
        ).reset_index()
        
        # 计算命中率
        season_stats['accuracy'] = season_stats['made'] / season_stats['shots'] * 100
        
        # 创建线图
        fig = px.line(
            season_stats,
            x='season',
            y='accuracy',
            markers=True,
            labels={
                'season': '赛季',
                'accuracy': '命中率 (%)'
            },
            title='科比历年投篮命中率趋势'
        )
        
        # 添加投篮次数的条形图
        fig.add_bar(
            x=season_stats['season'],
            y=season_stats['shots'],
            name='投篮次数',
            yaxis='y2',
            opacity=0.3
        )
        
        # 更新布局，添加第二个y轴
        fig.update_layout(
            xaxis_title='赛季',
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
        
        return fig
    
    def plot_clutch_performance(self, shot_data):
        """
        绘制关键时刻的表现对比
        
        参数:
            shot_data: 包含关键时刻标记和命中信息的DataFrame
            
        返回:
            plotly图形对象
        """
        # 计算关键时刻和非关键时刻的投篮次数和命中率
        clutch_stats = shot_data.groupby('is_clutch').agg(
            shots=('shot_made_flag', 'count'),
            made=('shot_made_flag', 'sum')
        ).reset_index()
        
        # 计算命中率
        clutch_stats['accuracy'] = clutch_stats['made'] / clutch_stats['shots'] * 100
        
        # 添加时刻标签
        clutch_stats['time_label'] = clutch_stats['is_clutch'].map({0: '常规时刻', 1: '关键时刻'})
        
        # 创建条形图
        fig = px.bar(
            clutch_stats,
            x='time_label',
            y='accuracy',
            color='time_label',
            text=clutch_stats['accuracy'].round(2).astype(str) + '%',
            labels={
                'time_label': '比赛时刻',
                'accuracy': '命中率 (%)'
            },
            title='科比在关键时刻vs常规时刻的投篮命中率对比'
        )
        
        # 更新布局
        fig.update_layout(
            xaxis_title='比赛时刻',
            yaxis_title='命中率 (%)',
            showlegend=False
        )
        
        return fig 