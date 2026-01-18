import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import streamlit as st

class DataProcessor:
    """
    数据处理类，负责数据的加载、清洗和预处理
    """
    
    def __init__(self, data_path):
        """
        初始化数据处理器
        
        参数:
            data_path: 数据文件路径
        """
        self.data_path = data_path
        self.data = None
        self.processed_data = None
        
    def load_data(self):
        """
        加载数据
        
        返回:
            加载的数据DataFrame
        """
        try:
            # 使用缓存加载数据，提高性能
            @st.cache_data
            def _load_data(path):
                return pd.read_csv(path)
            
            self.data = _load_data(self.data_path)
            return self.data
        except Exception as e:
            st.error(f"加载数据失败: {e}")
            return None
    
    def preprocess_data(self):
        """
        数据预处理：清洗、去重、归一化等
        
        返回:
            处理后的数据DataFrame
        """
        if self.data is None:
            self.load_data()
            
        if self.data is not None:
            # 创建数据副本进行处理
            df = self.data.copy()
            
            # 1. 处理缺失值
            # 对于shot_made_flag列，我们只保留有值的行（这是我们的目标变量）
            df = df.dropna(subset=['shot_made_flag'])
            
            # 对于其他列，可以根据具体情况选择填充或删除
            # 数值型列用均值填充
            numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
            for col in numeric_cols:
                if col != 'shot_made_flag' and df[col].isnull().sum() > 0:
                    df[col] = df[col].fillna(df[col].mean())
            
            # 分类列用众数填充
            categorical_cols = df.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                if df[col].isnull().sum() > 0:
                    df[col] = df[col].fillna(df[col].mode()[0])
            
            # 2. 去重
            df = df.drop_duplicates()
            
            # 3. 特征工程
            # 创建新特征：比赛剩余时间（秒）
            df['remaining_time'] = df['minutes_remaining'] * 60 + df['seconds_remaining']
            
            # 创建新特征：是否是关键时刻（最后2分钟）
            df['is_clutch'] = (df['remaining_time'] <= 120).astype(int)
            
            # 4. 归一化数值特征
            # 选择需要归一化的列
            cols_to_normalize = ['loc_x', 'loc_y', 'lat', 'lon', 'shot_distance', 'remaining_time']
            
            # 创建归一化器
            scaler = MinMaxScaler()
            
            # 应用归一化
            for col in cols_to_normalize:
                if col in df.columns:
                    df[f'{col}_normalized'] = scaler.fit_transform(df[[col]])
            
            # 5. 处理分类变量
            # 将shot_zone_area等分类变量转换为数值编码
            categorical_features = ['action_type', 'combined_shot_type', 'shot_type', 
                                   'shot_zone_area', 'shot_zone_basic', 'shot_zone_range',
                                   'opponent', 'period']
            
            for feature in categorical_features:
                if feature in df.columns:
                    # 创建哑变量
                    dummies = pd.get_dummies(df[feature], prefix=feature, drop_first=True)
                    # 合并到原始数据
                    df = pd.concat([df, dummies], axis=1)
            
            # 6. 保存处理后的数据
            self.processed_data = df
            
            return self.processed_data
        
        return None
    
    def get_shot_coordinates(self):
        """
        获取投篮坐标数据，用于绘制球场投篮图
        
        返回:
            包含坐标和命中信息的DataFrame
        """
        if self.processed_data is None:
            self.preprocess_data()
            
        if self.processed_data is not None:
            # 选择需要的列
            shot_data = self.processed_data[['loc_x', 'loc_y', 'shot_made_flag']].copy()
            
            # 转换坐标系，使其符合篮球场坐标
            # NBA数据中，篮筐位于(0,0)，右侧为正x，上方为正y
            # 我们需要调整坐标以便正确显示
            
            return shot_data
        
        return None
    
    def get_shot_types(self):
        """
        获取投篮类型数据，用于分析不同投篮方式
        
        返回:
            包含投篮类型和命中信息的DataFrame
        """
        if self.processed_data is None:
            self.preprocess_data()
            
        if self.processed_data is not None:
            # 选择需要的列
            shot_types = self.processed_data[['shot_id', 'action_type', 'combined_shot_type', 'shot_type', 
                                             'shot_zone_area', 'shot_zone_basic', 'shot_zone_range',
                                             'shot_made_flag', 'season']].copy()
            
            return shot_types
        
        return None
    
    def get_accuracy_data(self):
        """
        获取命中率分析数据
        
        返回:
            包含时间、位置、比赛等信息的DataFrame，用于命中率分析
        """
        if self.processed_data is None:
            self.preprocess_data()
            
        if self.processed_data is not None:
            # 选择需要的列
            accuracy_data = self.processed_data[['shot_id', 'shot_made_flag', 'period', 'minutes_remaining', 
                                                'seconds_remaining', 'remaining_time', 'is_clutch',
                                                'shot_distance', 'shot_zone_area', 'shot_zone_basic',
                                                'shot_zone_range', 'game_date', 'season', 'playoffs',
                                                'matchup', 'opponent']].copy()
            
            return accuracy_data
        
        return None
    
    def get_prediction_data(self):
        """
        获取用于预测的数据
        
        返回:
            用于训练预测模型的DataFrame
        """
        if self.processed_data is None:
            self.preprocess_data()
            
        if self.processed_data is not None:
            # 选择需要的特征列和目标列
            # 这里我们选择一些可能影响投篮命中率的特征
            features = ['loc_x_normalized', 'loc_y_normalized', 'shot_distance', 
                       'period', 'remaining_time', 'is_clutch', 'playoffs']
            
            # 添加之前创建的哑变量
            for col in self.processed_data.columns:
                if '_' in col and col.split('_')[0] in ['action_type', 'shot_zone', 'combined_shot_type']:
                    features.append(col)
            
            # 确保所有特征都在数据中
            valid_features = [f for f in features if f in self.processed_data.columns]
            
            # 创建特征矩阵和目标向量
            X = self.processed_data[valid_features]
            y = self.processed_data['shot_made_flag']
            
            return X, y
        
        return None, None 