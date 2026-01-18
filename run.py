import os
import sys

# 将项目根目录添加到Python路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# 运行Streamlit应用
if __name__ == "__main__":
    os.system("streamlit run app.py") 