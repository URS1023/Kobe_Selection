#!/bin/bash

# 科比投篮数据分析系统启动脚本

echo "======================================"
echo "    科比投篮数据分析系统启动程序"
echo "======================================"
echo
echo "正在启动应用程序，请稍候..."
echo

# 检查是否已安装Streamlit
if ! command -v streamlit &> /dev/null; then
    echo "错误: 未找到Streamlit，请确保已安装Streamlit库。"
    echo "您可以使用以下命令安装: pip install streamlit"
    echo
    read -p "按任意键退出..."
    exit 1
fi

# 检查app.py文件是否存在
if [ ! -f "app.py" ]; then
    echo "错误: 未找到app.py文件，请确保您在正确的目录中运行此脚本。"
    echo
    read -p "按任意键退出..."
    exit 1
fi

# 启动Streamlit应用
echo "启动Web服务器，请不要关闭此窗口..."
echo "应用程序将在您的默认浏览器中自动打开。"
echo
echo "如需退出，请按Ctrl+C或关闭此窗口。"
echo

# 启动应用程序
streamlit run app.py

# 如果streamlit命令执行失败
if [ $? -ne 0 ]; then
    echo
    echo "启动失败，请检查错误信息。"
    read -p "按任意键退出..."
    exit 1
fi

read -p "按任意键退出..." 