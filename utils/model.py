import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import joblib
import os

class ShotPredictionModel:
    """
    投篮命中率预测模型类
    """
    
    def __init__(self):
        """
        初始化模型
        """
        # 数据相关
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.feature_names = None
        
        # 模型相关
        self.models = {}  # 存储所有训练的模型
        self.best_model = None
        self.best_model_name = None
        
    def preprocess_data(self, X, y, test_size=0.2):
        """
        预处理数据，划分训练集和测试集
        
        参数:
            X: 特征矩阵
            y: 目标向量
            test_size: 测试集比例
            
        返回:
            训练集和测试集
        """
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        
        # 保存原始特征名称
        self.feature_names = list(X.columns) if hasattr(X, 'columns') else None
        
        # 标准化特征
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # 保存数据集，确保保留特征名称
        if hasattr(X, 'columns'):
            # 将标准化后的数组转换回DataFrame，保留原始列名
            self.X_train = pd.DataFrame(X_train_scaled, columns=X.columns)
            self.X_test = pd.DataFrame(X_test_scaled, columns=X.columns)
        else:
            self.X_train = X_train_scaled
            self.X_test = X_test_scaled
            
        self.y_train = y_train
        self.y_test = y_test
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train_models(self):
        """
        训练多个模型并选择最佳模型
        
        返回:
            模型性能对比DataFrame
        """
        if self.X_train is None or self.y_train is None:
            st.error("请先调用preprocess_data方法预处理数据")
            return None
        
        # 确保特征名称已保存
        if hasattr(self.X_train, 'columns'):
            self.feature_names = list(self.X_train.columns)
        elif self.feature_names is None:
            # 如果没有特征名称，创建默认特征名称
            if isinstance(self.X_train, np.ndarray):
                self.feature_names = [f"特征{i}" for i in range(self.X_train.shape[1])]
            else:
                st.warning("无法确定特征数量，特征名称可能不准确")
                self.feature_names = [f"特征{i}" for i in range(10)]  # 默认10个特征
        
        # 定义要训练的模型
        models = {
            '逻辑回归': LogisticRegression(max_iter=1000, random_state=42),
            '随机森林': RandomForestClassifier(n_estimators=100, random_state=42),
            '支持向量机': SVC(probability=True, random_state=42)
        }
        
        # 存储所有训练的模型
        self.models = {}
        
        # 存储模型性能
        results = []
        
        # 训练并评估每个模型
        for name, model in models.items():
            try:
                # 训练模型
                model.fit(self.X_train, self.y_train)
                
                # 保存训练好的模型
                self.models[name] = model
                
                # 在测试集上评估
                y_pred = model.predict(self.X_test)
                
                # 计算性能指标
                accuracy = accuracy_score(self.y_test, y_pred)
                precision = precision_score(self.y_test, y_pred)
                recall = recall_score(self.y_test, y_pred)
                f1 = f1_score(self.y_test, y_pred)
                
                # 添加到结果列表
                results.append({
                    '模型': name,
                    '准确率': accuracy,
                    '精确率': precision,
                    '召回率': recall,
                    'F1分数': f1
                })
            except Exception as e:
                st.error(f"训练{name}模型失败: {e}")
        
        if not results:
            st.error("所有模型训练失败")
            return None
        
        # 创建结果DataFrame
        results_df = pd.DataFrame(results)
        
        # 选择最佳模型（基于准确率）
        best_model_idx = results_df['准确率'].idxmax()
        best_model_name = results_df.loc[best_model_idx, '模型']
        
        # 保存最佳模型
        self.best_model = self.models[best_model_name]
        self.best_model_name = best_model_name
        
        # 输出特征名称信息
        st.info(f"模型训练使用了 {len(self.feature_names)} 个特征: {', '.join(self.feature_names[:5])}{'...' if len(self.feature_names) > 5 else ''}")
        
        return results_df
    
    def optimize_best_model(self):
        """
        对最佳模型进行超参数优化
        
        返回:
            优化后的最佳模型
        """
        if self.best_model is None:
            st.error("请先调用train_models方法训练模型")
            return None
        
        # 根据不同模型设置不同的参数网格
        if self.best_model_name == '逻辑回归':
            param_grid = {
                'C': [0.01, 0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga']
            }
        elif self.best_model_name == '随机森林':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        elif self.best_model_name == '支持向量机':
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'kernel': ['linear', 'rbf', 'poly'],
                'gamma': ['scale', 'auto', 0.1, 1]
            }
        else:
            st.error(f"不支持的模型类型: {self.best_model_name}")
            return None
        
        # 使用网格搜索进行超参数优化
        grid_search = GridSearchCV(
            self.best_model, 
            param_grid, 
            cv=5, 
            scoring='accuracy', 
            n_jobs=-1
        )
        
        # 训练
        with st.spinner(f"正在优化{self.best_model_name}模型，这可能需要一些时间..."):
            grid_search.fit(self.X_train, self.y_train)
        
        # 更新最佳模型
        self.best_model = grid_search.best_estimator_
        
        # 评估优化后的模型
        y_pred = self.best_model.predict(self.X_test)
        accuracy = accuracy_score(self.y_test, y_pred)
        
        return {
            '最佳参数': grid_search.best_params_,
            '优化后准确率': accuracy
        }
    
    def evaluate_model(self, model=None):
        """
        评估模型性能，生成混淆矩阵和ROC曲线
        
        参数:
            model: 要评估的模型，如果为None则使用最佳模型
            
        返回:
            包含混淆矩阵和ROC曲线的图形
        """
        if model is None:
            if self.best_model is None:
                st.error("请先调用train_models方法训练模型")
                return None
            model = self.best_model
        
        # 确保model是一个模型对象而不是列表
        if isinstance(model, list):
            st.error("模型参数错误：收到了列表而不是模型对象")
            if self.best_model is not None:
                st.info("使用最佳模型进行评估")
                model = self.best_model
            else:
                return None
        
        try:
            # 预测
            y_pred = model.predict(self.X_test)
            y_prob = model.predict_proba(self.X_test)[:, 1]
            
            # 计算混淆矩阵
            cm = confusion_matrix(self.y_test, y_pred)
            
            # 计算ROC曲线
            fpr, tpr, _ = roc_curve(self.y_test, y_prob)
            roc_auc = auc(fpr, tpr)
            
            # 创建图形
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # 绘制混淆矩阵
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1)
            ax1.set_title('混淆矩阵')
            ax1.set_xlabel('预测标签')
            ax1.set_ylabel('真实标签')
            
            # 绘制ROC曲线
            ax2.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC曲线 (AUC = {roc_auc:.2f})')
            ax2.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            ax2.set_xlim([0.0, 1.0])
            ax2.set_ylim([0.0, 1.05])
            ax2.set_xlabel('假阳性率')
            ax2.set_ylabel('真阳性率')
            ax2.set_title('接收者操作特征曲线')
            ax2.legend(loc="lower right")
            
            plt.tight_layout()
            
            return fig
        except Exception as e:
            st.error(f"评估模型时出错: {e}")
            return None
    
    def save_model(self, model_dir='models'):
        """
        保存模型
        
        参数:
            model_dir: 模型保存目录
        """
        if self.best_model is None:
            st.error("请先调用train_models方法训练模型")
            return
        
        # 创建模型目录
        os.makedirs(model_dir, exist_ok=True)
        
        # 保存最佳模型
        model_path = os.path.join(model_dir, f"{self.best_model_name}.joblib")
        joblib.dump(self.best_model, model_path)
        
        # 保存所有训练过的模型
        if hasattr(self, 'models') and self.models:
            for name, model in self.models.items():
                if model is not None:
                    model_path = os.path.join(model_dir, f"{name}.joblib")
                    joblib.dump(model, model_path)
        
        # 保存标准化器
        scaler_path = os.path.join(model_dir, "scaler.joblib")
        joblib.dump(self.scaler, scaler_path)
        
        # 保存特征名称
        if self.feature_names:
            feature_path = os.path.join(model_dir, "feature_names.joblib")
            joblib.dump(self.feature_names, feature_path)
            st.info(f"已保存 {len(self.feature_names)} 个特征名称")
        else:
            st.warning("无法获取特征名称，模型预测功能可能受限")
        
        st.success(f"模型已保存到 {model_dir} 目录")
    
    def load_model(self, model_name, model_dir='models'):
        """
        加载保存的模型
        
        参数:
            model_name: 模型名称
            model_dir: 模型保存目录
            
        返回:
            加载的模型
        """
        # 加载模型
        model_path = os.path.join(model_dir, f"{model_name}.joblib")
        if not os.path.exists(model_path):
            st.error(f"模型文件不存在: {model_path}")
            return None
        
        try:
            # 加载模型
            loaded_model = joblib.load(model_path)
            self.best_model = loaded_model
            self.best_model_name = model_name
            
            # 加载标准化器
            scaler_path = os.path.join(model_dir, "scaler.joblib")
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
            else:
                st.warning("未找到标准化器文件，预测结果可能不准确")
            
            # 加载特征名称
            feature_path = os.path.join(model_dir, "feature_names.joblib")
            if os.path.exists(feature_path):
                try:
                    self.feature_names = joblib.load(feature_path)
                    st.info(f"已加载 {len(self.feature_names)} 个特征名称")
                except Exception as e:
                    st.warning(f"加载特征名称失败: {e}")
                    # 尝试从模型中推断特征数量
                    if hasattr(loaded_model, 'coef_'):
                        n_features = loaded_model.coef_.shape[1]
                    elif hasattr(loaded_model, 'feature_importances_'):
                        n_features = len(loaded_model.feature_importances_)
                    else:
                        n_features = 8  # 默认特征数量
                    
                    # 创建默认特征名称
                    self.feature_names = ['loc_x_normalized', 'loc_y_normalized', 'shot_distance', 
                                         'period', 'remaining_time', 'is_clutch', 'playoffs', 
                                         'action_type_Jump Shot'][:n_features]
                    
                    # 如果默认特征不够，添加更多
                    if len(self.feature_names) < n_features:
                        for i in range(len(self.feature_names), n_features):
                            self.feature_names.append(f"特征{i}")
                    
                    st.info(f"已使用 {len(self.feature_names)} 个默认特征名称")
            else:
                st.warning("未找到特征名称文件，将使用默认特征名称")
                # 尝试从模型中推断特征数量
                if hasattr(loaded_model, 'coef_'):
                    n_features = loaded_model.coef_.shape[1]
                elif hasattr(loaded_model, 'feature_importances_'):
                    n_features = len(loaded_model.feature_importances_)
                else:
                    n_features = 8  # 默认特征数量
                
                # 创建默认特征名称
                self.feature_names = ['loc_x_normalized', 'loc_y_normalized', 'shot_distance', 
                                     'period', 'remaining_time', 'is_clutch', 'playoffs', 
                                     'action_type_Jump Shot'][:n_features]
                
                # 如果默认特征不够，添加更多
                if len(self.feature_names) < n_features:
                    for i in range(len(self.feature_names), n_features):
                        self.feature_names.append(f"特征{i}")
                
                st.info(f"已使用 {len(self.feature_names)} 个默认特征名称")
            
            return loaded_model
        except Exception as e:
            st.error(f"加载模型失败: {e}")
            return None
    
    def predict(self, features):
        """
        使用最佳模型进行预测
        
        参数:
            features: 特征数据
            
        返回:
            预测结果和概率
        """
        if self.best_model is None:
            st.error("请先训练或加载模型")
            return None, None
        
        try:
            # 确保特征名称匹配
            if self.feature_names:
                # 获取训练时的特征名称
                train_features = set(self.feature_names)
                # 获取预测时的特征名称
                pred_features = set(features.columns)
                
                # 检查是否有未知特征
                unknown_features = pred_features - train_features
                if unknown_features:
                    st.warning(f"发现未知特征: {', '.join(unknown_features)}。这些特征将被忽略。")
                    # 只保留训练时使用的特征
                    features = features[[col for col in features.columns if col in train_features]]
                
                # 检查是否缺少特征
                missing_features = train_features - pred_features
                if missing_features:
                    st.warning(f"缺少训练时使用的特征: {', '.join(missing_features)}。将使用0填充。")
                    # 添加缺失的特征并填充0
                    for feature in missing_features:
                        features[feature] = 0
                
                # 确保特征顺序与训练时一致
                features = features[self.feature_names]
            
            # 标准化特征
            features_scaled = self.scaler.transform(features)
            
            # 预测
            prediction = self.best_model.predict(features_scaled)
            probability = self.best_model.predict_proba(features_scaled)[:, 1]
            
            return prediction, probability
        except Exception as e:
            st.error(f"预测过程中出错: {e}")
            return None, None
    
    def get_feature_names(self):
        """
        获取训练时使用的特征名称
        
        返回:
            特征名称列表
        """
        return self.feature_names
    
    def feature_importance(self):
        """
        分析特征重要性
        
        返回:
            特征重要性图表
        """
        if self.best_model is None:
            st.error("请先训练模型")
            return None
        
        # 检查模型是否有feature_importances_属性
        if hasattr(self.best_model, 'feature_importances_'):
            # 随机森林等基于树的模型
            importances = self.best_model.feature_importances_
        elif hasattr(self.best_model, 'coef_'):
            # 线性模型如逻辑回归
            importances = np.abs(self.best_model.coef_[0])
        else:
            # 对于不支持特征重要性分析的模型（如SVM），提供友好提示
            st.warning(f"{self.best_model_name}模型不支持直接的特征重要性分析。")
            st.info("""
            您可以尝试以下方法：
            1. 使用随机森林或逻辑回归等支持特征重要性分析的模型
            2. 对于当前模型，可以使用排列重要性(Permutation Importance)方法进行分析，但这需要额外的计算
            """)
            
            # 检查是否有其他支持特征重要性的模型
            if hasattr(self, 'models'):
                alternative_models = []
                for name, model in self.models.items():
                    if model is not None and (hasattr(model, 'feature_importances_') or hasattr(model, 'coef_')):
                        alternative_models.append(name)
                
                if alternative_models:
                    st.info(f"您可以切换到以下模型查看特征重要性: {', '.join(alternative_models)}")
            
            return None
        
        # 获取特征名称
        if self.feature_names:
            feature_names = self.feature_names
        else:
            feature_names = [f"特征{i}" for i in range(len(importances))]
        
        # 创建特征重要性DataFrame
        feature_importance_df = pd.DataFrame({
            '特征': feature_names,
            '重要性': importances
        })
        
        # 按重要性排序
        feature_importance_df = feature_importance_df.sort_values('重要性', ascending=False)
        
        # 绘制特征重要性图表
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.barplot(x='重要性', y='特征', data=feature_importance_df.head(15), ax=ax)
        ax.set_title('特征重要性排名（前15名）')
        
        return fig 