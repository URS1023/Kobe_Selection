import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from utils.data_processor import DataProcessor
from utils.model import ShotPredictionModel
import os
import plotly.graph_objects as go

def prediction_page(data_processor):
    """
    投篮命中率预测页面
    
    参数:
        data_processor: 数据处理器实例
    """
    st.title("投篮命中率预测")
    
    # 确保数据已加载和预处理
    if data_processor.processed_data is None:
        if data_processor.data is None:
            data_processor.load_data()
        data_processor.preprocess_data()
    
    if data_processor.processed_data is not None:
        # 创建模型实例
        model = ShotPredictionModel()
        
        # 创建选项卡
        tab1, tab2, tab3 = st.tabs(["模型训练", "模型评估", "预测应用"])
        
        with tab1:
            st.subheader("训练投篮命中率预测模型")
            st.write("""
            本页面将使用机器学习算法训练一个投篮命中率预测模型，该模型可以根据投篮位置、比赛时间、对手等因素预测投篮是否命中。
            
            我们将尝试多种机器学习算法，包括：
            1. 逻辑回归
            2. 随机森林
            3. 支持向量机
            
            然后选择性能最好的模型进行进一步优化。
            """)
            
            # 获取预测数据
            X, y = data_processor.get_prediction_data()
            
            if X is not None and y is not None:
                # 显示特征信息
                st.write(f"特征数量: {X.shape[1]}")
                st.write(f"样本数量: {X.shape[0]}")
                
                # 训练模型
                if st.button("开始训练模型"):
                    with st.spinner("正在训练模型，这可能需要一些时间..."):
                        # 预处理数据
                        model.preprocess_data(X, y)
                        
                        # 训练模型
                        results_df = model.train_models()
                        
                        if results_df is not None:
                            st.success("模型训练完成！")
                            
                            # 显示模型性能对比
                            st.subheader("模型性能对比")
                            st.dataframe(results_df.style.highlight_max(axis=0, subset=['准确率', '精确率', '召回率', 'F1分数']))
                            
                            # 绘制性能对比图
                            fig, ax = plt.subplots(figsize=(10, 6))
                            results_df.set_index('模型')[['准确率', '精确率', '召回率', 'F1分数']].plot(kind='bar', ax=ax)
                            ax.set_title('不同模型性能对比')
                            ax.set_ylabel('得分')
                            ax.set_ylim(0, 1)
                            plt.xticks(rotation=45)
                            st.pyplot(fig)
                            
                            # 显示最佳模型
                            st.write(f"最佳模型: **{model.best_model_name}**，准确率: {results_df.loc[results_df['模型'] == model.best_model_name, '准确率'].values[0]:.4f}")
                            
                            # 保存模型
                            try:
                                # 创建模型目录
                                os.makedirs('models', exist_ok=True)
                                # 保存模型
                                model.save_model()
                                st.success("模型已成功保存！可以在'模型评估'和'预测应用'选项卡中使用。")
                            except Exception as e:
                                st.error(f"保存模型失败: {e}")
                            
                            # 优化最佳模型
                            st.subheader("优化最佳模型（可选）")
                            
                            if st.button("优化最佳模型"):
                                with st.spinner(f"正在优化{model.best_model_name}模型，这可能需要一些时间..."):
                                    optimization_results = model.optimize_best_model()
                                    
                                    if optimization_results is not None:
                                        st.success("模型优化完成！")
                                        
                                        # 显示优化结果
                                        st.write("最佳参数:")
                                        st.json(optimization_results['最佳参数'])
                                        
                                        st.write(f"优化后准确率: {optimization_results['优化后准确率']:.4f}")
                                        
                                        # 保存优化后的模型
                                        try:
                                            # 创建模型目录
                                            os.makedirs('models', exist_ok=True)
                                            # 保存模型
                                            model.save_model(model_dir='models')
                                            st.success("优化后的模型已成功保存！")
                                        except Exception as e:
                                            st.error(f"保存优化后的模型失败: {e}")
                        else:
                            st.error("模型训练失败！")
            else:
                st.error("获取预测数据失败！")
        
        with tab2:
            st.subheader("模型评估")
            
            # 检查是否有保存的模型
            models_dir = 'models'
            if os.path.exists(models_dir) and any(f.endswith('.joblib') for f in os.listdir(models_dir) if f != 'scaler.joblib'):
                # 获取所有模型文件
                model_files = [f.replace('.joblib', '') for f in os.listdir(models_dir) if f.endswith('.joblib') and f != 'scaler.joblib']
                
                # 创建模型选择器
                selected_model = st.selectbox(
                    "选择要评估的模型:",
                    options=model_files
                )
                
                if selected_model:
                    # 加载模型
                    loaded_model = model.load_model(selected_model)
                    
                    if loaded_model is not None:
                        st.success(f"成功加载模型: {selected_model}")
                        
                        # 获取预测数据
                        X, y = data_processor.get_prediction_data()
                        
                        if X is not None and y is not None:
                            # 预处理数据
                            model.preprocess_data(X, y)
                            
                            # 评估模型
                            st.subheader("模型性能评估")
                            
                            # 绘制混淆矩阵和ROC曲线
                            fig = model.evaluate_model()
                            
                            if fig is not None:
                                st.pyplot(fig)
                                
                                # 分析特征重要性
                                st.subheader("特征重要性分析")
                                
                                # 绘制特征重要性图
                                fig = model.feature_importance()
                                
                                if fig is not None:
                                    st.pyplot(fig)
                                    
                                    st.write("""
                                    特征重要性分析可以帮助我们理解哪些因素对投篮命中率影响最大。从图中可以看出：
                                    
                                    1. 投篮距离是影响命中率的重要因素，这符合篮球的基本规律。
                                    2. 投篮位置（loc_x, loc_y）也有显著影响，某些位置的投篮更容易命中。
                                    3. 比赛时间和阶段也是重要因素，反映了球员在不同时间点的表现差异。
                                    4. 投篮类型的重要性也很高，不同的投篮动作有不同的命中概率。
                                    
                                    这些发现可以帮助球员和教练制定更有针对性的训练和比赛策略。
                                    """)
                                else:
                                    st.warning("该模型不支持特征重要性分析。")
                            else:
                                st.error("模型评估失败！")
                        else:
                            st.error("获取预测数据失败！")
                    else:
                        st.error(f"加载模型失败: {selected_model}")
            else:
                st.warning("没有找到保存的模型。请先在'模型训练'选项卡中训练并保存模型。")
        
        with tab3:
            st.subheader("投篮命中率预测应用")
            st.write("""
            使用训练好的模型预测投篮命中率。您可以通过调整下面的参数来模拟不同条件下的投篮，系统将预测该投篮的命中概率。
            """)
            
            # 检查是否有保存的模型
            models_dir = 'models'
            if os.path.exists(models_dir) and any(f.endswith('.joblib') for f in os.listdir(models_dir) if f != 'scaler.joblib'):
                # 获取所有模型文件
                model_files = [f.replace('.joblib', '') for f in os.listdir(models_dir) if f.endswith('.joblib') and f != 'scaler.joblib']
                
                # 创建模型选择器
                selected_model = st.selectbox(
                    "选择要使用的预测模型:",
                    options=model_files,
                    key="prediction_model_selector"
                )
                
                if selected_model:
                    # 加载模型
                    loaded_model = model.load_model(selected_model)
                    
                    if loaded_model is not None:
                        st.success(f"成功加载模型: {selected_model}")
                        
                        # 创建投篮参数输入界面
                        st.subheader("输入投篮参数")
                        
                        # 创建两列布局
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # 投篮位置
                            st.write("投篮位置")
                            loc_x = st.slider("水平位置 (英尺，负值表示左侧)", -25.0, 25.0, 0.0)
                            loc_y = st.slider("垂直位置 (英尺，0表示篮筐位置)", 0.0, 40.0, 15.0)
                            
                            # 计算投篮距离
                            shot_distance = np.sqrt(loc_x**2 + loc_y**2)
                            st.write(f"投篮距离: {shot_distance:.2f} 英尺")
                            
                            # 比赛信息
                            st.write("比赛信息")
                            period = st.selectbox("比赛节数", options=[1, 2, 3, 4, 5, 6, 7], index=0)
                            minutes_remaining = st.slider("剩余分钟数", 0, 11, 5)
                            seconds_remaining = st.slider("剩余秒数", 0, 59, 30)
                            
                            # 计算总剩余时间
                            remaining_time = minutes_remaining * 60 + seconds_remaining
                            
                            # 是否是关键时刻
                            is_clutch = 1 if remaining_time <= 120 else 0
                            st.write(f"关键时刻: {'是' if is_clutch == 1 else '否'}")
                        
                        with col2:
                            # 投篮类型
                            st.write("投篮类型")
                            shot_type = st.selectbox(
                                "投篮类型",
                                options=["2PT Field Goal", "3PT Field Goal"],
                                index=0
                            )
                            
                            # 根据位置判断是否是三分球
                            is_three_pt = 1 if shot_distance > 23.75 else 0
                            if (shot_type == "3PT Field Goal" and is_three_pt == 0) or (shot_type == "2PT Field Goal" and is_three_pt == 1):
                                st.warning(f"注意：您选择的投篮类型与投篮距离不匹配。距离 {shot_distance:.2f} 英尺{'应该' if is_three_pt == 1 else '不应该'}是三分球。")
                            
                            # 投篮区域
                            if shot_distance < 8:
                                shot_zone_basic = "Restricted Area" if shot_distance < 4 else "In The Paint (Non-RA)"
                            elif shot_distance < 16:
                                shot_zone_basic = "Mid-Range"
                            elif shot_distance < 23.75:
                                shot_zone_basic = "Mid-Range"
                            else:
                                shot_zone_basic = "Above the Break 3" if abs(loc_x) > 22 else "Corner 3"
                            
                            st.write(f"投篮区域: {shot_zone_basic}")
                            
                            # 其他信息
                            st.write("其他信息")
                            playoffs = st.selectbox("是否季后赛", options=["否", "是"], index=0)
                            playoffs = 1 if playoffs == "是" else 0
                            
                            action_type = st.selectbox(
                                "投篮动作",
                                options=["Jump Shot", "Layup Shot", "Dunk Shot", "Fadeaway Jump Shot", "Driving Layup Shot"],
                                index=0
                            )
                        
                        # 预测按钮
                        if st.button("预测命中率"):
                            # 准备特征数据
                            # 注意：这里的特征需要与训练模型时使用的特征一致
                            
                            # 获取训练时使用的特征名称
                            feature_names = model.get_feature_names()
                            
                            if feature_names is not None:
                                st.info(f"模型训练时使用了 {len(feature_names)} 个特征。")
                                
                                # 标准化位置坐标
                                loc_x_normalized = loc_x / 25.0  # 假设最大值为25
                                loc_y_normalized = loc_y / 40.0  # 假设最大值为40
                                
                                # 创建特征字典
                                features = {}
                                
                                # 添加基本特征
                                basic_features = {
                                    'loc_x_normalized': loc_x_normalized,
                                    'loc_y_normalized': loc_y_normalized,
                                    'shot_distance': shot_distance,
                                    'period': period,
                                    'remaining_time': remaining_time,
                                    'is_clutch': is_clutch,
                                    'playoffs': playoffs
                                }
                                
                                # 只添加训练时使用的特征
                                for name, value in basic_features.items():
                                    if name in feature_names:
                                        features[name] = [value]
                                
                                # 处理分类特征
                                # 检查action_type特征
                                action_type_feature = f'action_type_{action_type}'
                                # 如果精确的action_type不在特征列表中，尝试查找类似的特征
                                if action_type_feature not in feature_names:
                                    # 查找所有action_type开头的特征
                                    action_type_features = [f for f in feature_names if f.startswith('action_type_')]
                                    if action_type_features:
                                        st.warning(f"未找到特征 '{action_type_feature}'。将使用可用的action_type特征。")
                                        # 使用第一个可用的action_type特征
                                        action_type_feature = action_type_features[0]
                                
                                # 添加action_type特征
                                if action_type_feature in feature_names:
                                    features[action_type_feature] = [1]
                                
                                # 创建特征DataFrame
                                features_df = pd.DataFrame(features)
                                
                                # 预测
                                prediction, probability = model.predict(features_df)
                                
                                if prediction is not None and probability is not None:
                                    # 显示预测结果
                                    st.subheader("预测结果")
                                    
                                    # 创建仪表盘显示命中概率
                                    fig = go.Figure(go.Indicator(
                                        mode="gauge+number",
                                        value=probability[0] * 100,
                                        title={'text': "命中概率 (%)"},
                                        gauge={
                                            'axis': {'range': [0, 100]},
                                            'bar': {'color': "darkgreen"},
                                            'steps': [
                                                {'range': [0, 30], 'color': "red"},
                                                {'range': [30, 70], 'color': "orange"},
                                                {'range': [70, 100], 'color': "green"}
                                            ],
                                            'threshold': {
                                                'line': {'color': "black", 'width': 4},
                                                'thickness': 0.75,
                                                'value': probability[0] * 100
                                            }
                                        }
                                    ))
                                    
                                    fig.update_layout(
                                        height=400,
                                        margin=dict(l=20, r=20, t=50, b=20)
                                    )
                                    
                                    st.plotly_chart(fig)
                                    
                                    # 显示预测结果
                                    result = "命中" if prediction[0] == 1 else "未命中"
                                    st.write(f"预测结果: **{result}**")
                                    st.write(f"命中概率: **{probability[0]*100:.2f}%**")
                                    
                                    # 添加解释
                                    st.subheader("影响因素分析")
                                    
                                    factors = []
                                    
                                    # 分析投篮距离
                                    if shot_distance < 5:
                                        factors.append("近距离投篮（小于5英尺）通常有较高的命中率。")
                                    elif shot_distance > 23.75:
                                        factors.append("三分球距离（大于23.75英尺）通常命中率较低。")
                                    
                                    # 分析投篮区域
                                    if shot_zone_basic == "Restricted Area":
                                        factors.append("禁区内投篮通常有较高的命中率。")
                                    elif shot_zone_basic == "Mid-Range":
                                        factors.append("中距离投篮是科比的强项，但整体命中率低于禁区投篮。")
                                    
                                    # 分析比赛时间
                                    if is_clutch == 1:
                                        factors.append("关键时刻（最后2分钟）的投篮通常面临更大的防守压力。")
                                    
                                    # 分析投篮动作
                                    if action_type == "Dunk Shot":
                                        factors.append("扣篮通常有很高的命中率。")
                                    elif action_type == "Jump Shot":
                                        factors.append("跳投是最常见的投篮方式，命中率适中。")
                                    elif action_type == "Fadeaway Jump Shot":
                                        factors.append("后仰跳投是高难度动作，但科比擅长这种投篮。")
                                    
                                    # 显示影响因素
                                    for factor in factors:
                                        st.write(f"- {factor}")
                            else:
                                st.error("无法获取模型的特征信息，请重新训练模型。")
                    else:
                        st.error(f"加载模型失败: {selected_model}")
            else:
                st.warning("没有找到保存的模型。请先在'模型训练'选项卡中训练并保存模型。")
    else:
        st.error("数据处理失败！请返回数据概览页面执行数据预处理。") 