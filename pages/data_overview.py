import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from utils.data_processor import DataProcessor

def data_overview_page(data_processor):
    """
    数据概览页面
    
    参数:
        data_processor: 数据处理器实例
    """
    st.title("数据概览")
    
    # 加载原始数据
    if data_processor.data is None:
        data_processor.load_data()
    
    if data_processor.data is not None:
        # 显示数据基本信息
        st.subheader("1. 数据基本信息")
        
        # 显示数据集大小
        st.write(f"数据集大小: {data_processor.data.shape[0]} 行 × {data_processor.data.shape[1]} 列")
        
        # 显示数据前几行
        st.write("数据预览:")
        st.dataframe(data_processor.data.head())
        
        # 显示数据类型
        st.write("数据类型:")
        st.dataframe(pd.DataFrame(data_processor.data.dtypes, columns=['数据类型']))
        
        # 显示缺失值信息
        st.subheader("2. 缺失值分析")
        
        # 计算每列的缺失值数量和百分比
        missing_data = pd.DataFrame({
            '缺失值数量': data_processor.data.isnull().sum(),
            '缺失值百分比': data_processor.data.isnull().sum() / len(data_processor.data) * 100
        })
        
        # 只显示有缺失值的列
        missing_data = missing_data[missing_data['缺失值数量'] > 0]
        
        if not missing_data.empty:
            st.write("缺失值统计:")
            st.dataframe(missing_data)
            
            # 绘制缺失值柱状图
            fig, ax = plt.subplots(figsize=(10, 6))
            missing_data['缺失值百分比'].sort_values(ascending=False).plot(kind='bar', ax=ax)
            ax.set_title('各特征缺失值百分比')
            ax.set_ylabel('缺失值百分比 (%)')
            ax.set_xlabel('特征')
            plt.xticks(rotation=45)
            st.pyplot(fig)
        else:
            st.write("数据集中没有缺失值。")
        
        # 显示数据统计信息
        st.subheader("3. 数据统计分析")
        
        # 数值型列的统计信息
        numeric_cols = data_processor.data.select_dtypes(include=['float64', 'int64']).columns
        if len(numeric_cols) > 0:
            st.write("数值型特征统计信息:")
            st.dataframe(data_processor.data[numeric_cols].describe())
            
            # 绘制数值特征的分布图
            st.write("数值特征分布:")
            
            # 选择要显示的特征
            selected_features = st.multiselect(
                "选择要查看分布的特征:",
                options=numeric_cols.tolist(),
                default=numeric_cols[:min(3, len(numeric_cols))].tolist()
            )
            
            if selected_features:
                for feature in selected_features:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    sns.histplot(data_processor.data[feature].dropna(), kde=True, ax=ax)
                    ax.set_title(f'{feature} 分布')
                    st.pyplot(fig)
        
        # 分类型列的统计信息
        categorical_cols = data_processor.data.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            st.write("分类特征统计信息:")
            
            # 选择要显示的特征
            selected_cat_features = st.multiselect(
                "选择要查看统计的分类特征:",
                options=categorical_cols.tolist(),
                default=categorical_cols[:min(3, len(categorical_cols))].tolist()
            )
            
            if selected_cat_features:
                for feature in selected_cat_features:
                    # 计算每个类别的数量
                    value_counts = data_processor.data[feature].value_counts()
                    
                    # 显示前10个类别
                    st.write(f"{feature} 类别分布 (前10个):")
                    st.dataframe(value_counts.head(10))
                    
                    # 绘制条形图
                    fig, ax = plt.subplots(figsize=(10, 6))
                    value_counts.head(10).plot(kind='bar', ax=ax)
                    ax.set_title(f'{feature} 类别分布 (前10个)')
                    ax.set_ylabel('数量')
                    plt.xticks(rotation=45)
                    st.pyplot(fig)
        
        # 数据预处理
        st.subheader("4. 数据预处理")
        
        if st.button("执行数据预处理"):
            with st.spinner("正在进行数据预处理..."):
                processed_data = data_processor.preprocess_data()
                
                if processed_data is not None:
                    st.success("数据预处理完成！")
                    
                    # 显示处理后的数据
                    st.write("处理后的数据预览:")
                    st.dataframe(processed_data.head())
                    
                    # 显示处理后的数据形状
                    st.write(f"处理后的数据集大小: {processed_data.shape[0]} 行 × {processed_data.shape[1]} 列")
                    
                    # 显示新增的特征
                    new_features = [col for col in processed_data.columns if col not in data_processor.data.columns]
                    if new_features:
                        st.write("新增特征:")
                        st.write(", ".join(new_features))
                else:
                    st.error("数据预处理失败！")
    else:
        st.error("加载数据失败！请检查数据文件路径。") 