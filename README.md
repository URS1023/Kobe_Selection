# 科比投篮数据分析系统 🏀

[![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.22.0-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📋 项目简介

科比投篮数据分析系统是一个基于 **Streamlit** 框架开发的数据可视化与分析应用程序，旨在对科比·布莱恩特(Kobe Bryant)职业生涯中的投篮数据进行深入分析和可视化展示。系统集成了数据预处理、可视化分析、统计分析和机器学习预测等功能，为篮球数据分析提供了一个完整的解决方案。

## ✨ 功能特点

### 1. 用户认证系统
- ✅ 用户注册与登录功能
- ✅ 密码加密存储（SHA-256哈希）
- ✅ 管理员权限管理
- ✅ MySQL数据库用户管理

### 2. 数据概览
- 📊 数据集基本信息展示（数据维度、数据类型）
- 📈 缺失值统计分析
- 📉 数值特征和分类特征的统计信息
- 🔍 数据分布可视化
- ⚙️ 数据预处理功能（缺失值处理、特征工程）

### 3. 投篮位置分析
- 🎯 投篮位置分布散点图（命中/未命中可视化）
- 🔥 投篮热力图（投篮频率分布）
- 📍 不同区域的命中率对比
- 📏 投篮距离与命中率关系分析

### 4. 进攻方式分析
- 🏃 不同投篮类型的分布（饼图）
- 📊 投篮类型命中率对比（条形图）
- 📅 投篮类型随赛季的变化趋势
- 🔎 投篮类型详细分析（可筛选）

### 5. 投篮命中率分析
- ⏰ 不同比赛阶段的命中率分析
- 🏆 常规赛 vs 季后赛命中率对比
- 📅 历年投篮命中率趋势
- 👥 对阵不同对手的命中率对比
- ⚡ 关键时刻（Clutch Time）表现分析

### 6. 投篮命中率预测
- 🤖 多种机器学习模型（逻辑回归、随机森林、支持向量机）
- 📊 模型性能评估（准确率、精确率、召回率、F1分数）
- 📈 混淆矩阵和ROC曲线可视化
- 🎯 特征重要性分析
- 💡 超参数优化（Grid Search）
- 🔮 实时投篮命中率预测（交互式输入）

## 🛠️ 技术栈

### 前端框架
- **Streamlit** - Web应用开发框架

### 数据处理
- **Pandas** - 数据处理和分析
- **NumPy** - 数值计算

### 数据可视化
- **Matplotlib** - 基础图表绘制
- **Seaborn** - 统计图表
- **Plotly** - 交互式可视化

### 机器学习
- **Scikit-learn** - 机器学习算法库
- **Joblib** - 模型序列化存储

### 数据库
- **PyMySQL** - MySQL数据库连接

### 其他工具
- **Pillow** - 图像处理

## 📁 项目结构

```
Kobe_Selection/
│
├── app.py                      # 主应用入口文件
├── run.py                      # 应用运行脚本
├── init_db.py                  # 数据库初始化脚本
├── requirements.txt            # 项目依赖
├── start.bat                   # Windows启动脚本
├── start.sh                    # Linux/macOS启动脚本
├── data.csv                    # 科比投篮数据集
│
├── pages/                      # 页面模块
│   ├── __init__.py
│   ├── login.py                # 登录注册页面
│   ├── data_overview.py        # 数据概览页面
│   ├── shot_position.py        # 投篮位置分析页面
│   ├── shot_type.py            # 进攻方式分析页面
│   ├── accuracy_analysis.py    # 命中率分析页面
│   └── prediction.py           # 预测页面
│
├── utils/                      # 工具模块
│   ├── __init__.py
│   ├── data_processor.py       # 数据处理器
│   ├── model.py                # 机器学习模型
│   └── visualization.py        # 可视化工具
│
└── models/                     # 模型存储目录（自动生成）
    ├── feature_names.joblib    # 特征名称
    ├── scaler.joblib           # 数据标准化器
    ├── 逻辑回归.joblib         # 逻辑回归模型
    ├── 随机森林.joblib         # 随机森林模型
    └── 支持向量机.joblib       # 支持向量机模型
```

## 🚀 快速开始

### 环境要求

- Python 3.7 或更高版本
- MySQL 5.7+ 或 MySQL 8.0+
- 推荐使用虚拟环境（Virtual Environment）

### 安装步骤

#### 1. 克隆项目

```bash
git clone <repository-url>
cd Kobe_Selection
```

#### 2. 创建虚拟环境（推荐）

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

#### 3. 安装依赖

```bash
pip install -r requirements.txt
```

#### 4. 配置数据库

确保MySQL服务已启动，然后修改 `pages/login.py` 文件中的数据库连接配置：

```python
DB_CONFIG = {
    'host': 'localhost',      # 数据库主机地址
    'user': 'root',           # 数据库用户名
    'password': '123456',     # 数据库密码（请修改为您的密码）
    'database': 'kobe_analysis',  # 数据库名称
    'charset': 'utf8mb4',
    'cursorclass': pymysql.cursors.DictCursor
}
```

**可选**：如果需要手动初始化数据库，可以运行：

```bash
python init_db.py
```

#### 5. 准备数据文件

确保 `data.csv` 文件位于项目根目录。如果没有，请从数据源获取科比投篮数据。

### 启动应用

#### 方式一：使用启动脚本（推荐）

**Windows系统：**

双击运行 `start.bat` 文件，或在命令行中执行：

```bash
start.bat
```

**Linux/macOS系统：**

```bash
# 先赋予执行权限
chmod +x start.sh
# 运行启动脚本
./start.sh
```

#### 方式二：手动启动

```bash
streamlit run app.py
```

启动成功后，浏览器会自动打开应用，默认地址为：**http://localhost:8501**

### 初次使用

1. 系统首次运行时会自动创建数据库 `kobe_analysis` 和用户表 `users`
2. 默认管理员账号：
   - 用户名：`admin`
   - 密码：`admin123`
3. 首次使用建议先进入"数据概览"页面执行数据预处理

## 📖 使用指南

### 数据概览

1. 进入"数据概览"页面
2. 查看数据集的基本信息、缺失值统计和特征分布
3. 点击"执行数据预处理"按钮进行数据清洗和特征工程
4. 预处理完成后，可以进入其他分析页面

### 投篮位置分析

- **投篮位置分布**：查看科比在球场上的投篮位置分布图
- **投篮热力图**：分析投篮频率的热力分布
- **区域命中率**：比较不同区域的投篮命中率
- **距离分析**：分析投篮距离与命中率的关系

### 进攻方式分析

- **投篮类型分布**：查看科比最常用的投篮类型
- **投篮类型命中率**：比较不同投篮类型的命中率
- **投篮类型趋势**：观察投篮类型随赛季的变化

### 命中率分析

- **时间分析**：分析不同比赛阶段和剩余时间的命中率
- **对手分析**：比较对阵不同对手的命中率
- **赛季趋势**：查看历年命中率变化趋势
- **关键时刻表现**：分析关键时刻的投篮表现

### 投篮命中率预测

#### 模型训练

1. 进入"投篮命中率预测"页面的"模型训练"选项卡
2. 点击"开始训练模型"按钮
3. 等待训练完成，查看模型性能对比
4. 可选：点击"优化最佳模型"进行超参数优化
5. 训练完成后，模型会自动保存到 `models` 目录

#### 模型评估

1. 进入"模型评估"选项卡
2. 选择要评估的模型
3. 查看混淆矩阵、ROC曲线和特征重要性分析

#### 预测应用

1. 进入"预测应用"选项卡
2. 选择已训练的模型
3. 输入投篮参数（位置、距离、比赛信息等）
4. 点击"预测命中率"查看预测结果

## 🔧 配置说明

### 数据库配置

数据库配置位于 `pages/login.py` 文件中：

```python
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': 'your_password',
    'database': 'kobe_analysis',
    'charset': 'utf8mb4',
    'cursorclass': pymysql.cursors.DictCursor
}
```

### 数据文件路径

数据文件路径在 `app.py` 中配置：

```python
DATA_PATH = "data.csv"  # 可修改为您的数据文件路径
```

## 📝 注意事项

1. ⚠️ **数据文件**：确保 `data.csv` 文件位于项目根目录
2. ⚠️ **数据库连接**：首次运行时需要连接到MySQL数据库
3. ⚠️ **模型存储**：训练的模型会保存在 `models` 目录下
4. ⚠️ **密码安全**：生产环境中请修改默认管理员密码
5. ⚠️ **数据预处理**：建议先完成数据预处理，再进行其他分析

## 🐛 问题排查

### 常见问题

#### 1. MySQL连接失败

**症状**：提示"数据库连接失败"

**解决方案**：
- 检查MySQL服务是否已启动
- 验证数据库连接配置（用户名、密码、主机地址）
- 确认数据库用户有创建数据库的权限

#### 2. 数据加载失败

**症状**：提示"加载数据失败"

**解决方案**：
- 确认 `data.csv` 文件存在于项目根目录
- 检查数据文件格式是否正确
- 查看文件编码是否为UTF-8

#### 3. 依赖包安装失败

**症状**：`pip install` 报错

**解决方案**：
- 使用国内镜像源：`pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`
- 升级pip：`python -m pip install --upgrade pip`
- 检查Python版本是否符合要求（3.7+）

#### 4. Streamlit启动失败

**症状**：`streamlit run app.py` 报错

**解决方案**：
- 确认已安装Streamlit：`pip install streamlit`
- 检查端口8501是否被占用
- 尝试使用其他端口：`streamlit run app.py --server.port 8502`

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

本项目采用 MIT 许可证。

## 👨‍💻 作者

项目开发团队

## 📧 联系方式

如有任何问题或建议，请联系系统开发团队。

---

**⭐ 如果这个项目对您有帮助，欢迎 Star！**
