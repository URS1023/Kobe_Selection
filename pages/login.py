import streamlit as st
import hashlib
import time
import pymysql
import re

# 数据库连接配置
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '123456',
    'database': 'kobe_analysis',
    'charset': 'utf8mb4',
    'cursorclass': pymysql.cursors.DictCursor
}

def init_database():
    """
    初始化数据库，创建用户表
    """
    try:
        # 连接数据库
        connection = pymysql.connect(
            host=DB_CONFIG['host'],
            user=DB_CONFIG['user'],
            password=DB_CONFIG['password'],
            charset=DB_CONFIG['charset'],
            cursorclass=DB_CONFIG['cursorclass']
        )
        
        with connection.cursor() as cursor:
            # 创建数据库（如果不存在）
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DB_CONFIG['database']} DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
            
            # 使用数据库
            cursor.execute(f"USE {DB_CONFIG['database']}")
            
            # 创建用户表
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                username VARCHAR(50) UNIQUE NOT NULL,
                password VARCHAR(100) NOT NULL,
                email VARCHAR(100),
                role VARCHAR(20) DEFAULT 'user',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """)
            
            # 检查是否已存在管理员账号
            cursor.execute("SELECT * FROM users WHERE username = 'admin'")
            admin = cursor.fetchone()
            
            # 如果不存在管理员账号，则创建
            if not admin:
                hashed_password = hashlib.sha256("admin123".encode()).hexdigest()
                cursor.execute(
                    "INSERT INTO users (username, password, email, role) VALUES (%s, %s, %s, %s)",
                    ("admin", hashed_password, "admin@example.com", "admin")
                )
            
            # 提交事务
            connection.commit()
            
        return True
    except Exception as e:
        st.error(f"初始化数据库失败: {e}")
        return False
    finally:
        if 'connection' in locals() and connection.open:
            connection.close()

def check_password(username, password):
    """
    检查用户名和密码是否正确
    
    参数:
        username: 用户名
        password: 密码
        
    返回:
        是否验证成功，用户角色
    """
    try:
        # 连接数据库
        connection = pymysql.connect(**DB_CONFIG)
        
        with connection.cursor() as cursor:
            # 查询用户
            cursor.execute("SELECT * FROM users WHERE username = %s", (username,))
            user = cursor.fetchone()
            
            # 如果用户存在，验证密码
            if user:
                hashed_password = hashlib.sha256(password.encode()).hexdigest()
                if user['password'] == hashed_password:
                    return True, user['role']
            
            return False, None
    except Exception as e:
        st.error(f"数据库查询失败: {e}")
        return False, None
    finally:
        if 'connection' in locals() and connection.open:
            connection.close()

def register_user(username, password, email):
    """
    注册新用户
    
    参数:
        username: 用户名
        password: 密码
        email: 电子邮箱
        
    返回:
        是否注册成功
    """
    try:
        # 连接数据库
        connection = pymysql.connect(**DB_CONFIG)
        
        with connection.cursor() as cursor:
            # 检查用户名是否已存在
            cursor.execute("SELECT * FROM users WHERE username = %s", (username,))
            if cursor.fetchone():
                return False, "用户名已存在"
            
            # 检查邮箱是否已存在
            if email:
                cursor.execute("SELECT * FROM users WHERE email = %s", (email,))
                if cursor.fetchone():
                    return False, "邮箱已被使用"
            
            # 对密码进行哈希处理
            hashed_password = hashlib.sha256(password.encode()).hexdigest()
            
            # 插入新用户
            cursor.execute(
                "INSERT INTO users (username, password, email, role) VALUES (%s, %s, %s, %s)",
                (username, hashed_password, email, "user")
            )
            
            # 提交事务
            connection.commit()
            
            return True, "注册成功"
    except Exception as e:
        st.error(f"注册用户失败: {e}")
        return False, f"注册失败: {e}"
    finally:
        if 'connection' in locals() and connection.open:
            connection.close()

def validate_email(email):
    """
    验证邮箱格式
    
    参数:
        email: 电子邮箱
        
    返回:
        是否有效
    """
    if not email:  # 允许邮箱为空
        return True
    
    pattern = r'^[\w\.-]+@[\w\.-]+\.\w+$'
    return re.match(pattern, email) is not None

def validate_password(password):
    """
    验证密码强度
    
    参数:
        password: 密码
        
    返回:
        是否有效
    """
    # 密码长度至少为6位
    if len(password) < 6:
        return False, "密码长度至少为6位"
    
    return True, ""

def login_register_page():
    """
    登录和注册页面
    
    返回:
        是否登录成功
    """
    # 初始化数据库
    init_database()
    
    # 设置页面标题
    st.title("科比投篮数据分析系统")
    
    # 创建选项卡
    tab1, tab2 = st.tabs(["登录", "注册"])
    
    # 登录选项卡
    with tab1:
        st.subheader("用户登录")
        
        # 添加登录表单
        with st.form("login_form"):
            username = st.text_input("用户名")
            password = st.text_input("密码", type="password")
            submit_button = st.form_submit_button("登录")
            
            if submit_button:
                if not username or not password:
                    st.error("用户名和密码不能为空")
                else:
                    success, role = check_password(username, password)
                    if success:
                        # 登录成功
                        st.success("登录成功！")
                        # 设置会话状态
                        st.session_state.logged_in = True
                        st.session_state.username = username
                        st.session_state.user_role = role
                        # 添加延迟，让用户看到成功消息
                        time.sleep(1)
                        # 重新加载页面
                        st.experimental_rerun()
                    else:
                        # 登录失败
                        st.error("用户名或密码错误，请重试！")
                        st.session_state.logged_in = False
    
    # 注册选项卡
    with tab2:
        st.subheader("用户注册")
        
        # 添加注册表单
        with st.form("register_form"):
            new_username = st.text_input("用户名", key="reg_username")
            new_password = st.text_input("密码", type="password", key="reg_password")
            confirm_password = st.text_input("确认密码", type="password")
            email = st.text_input("电子邮箱（可选）")
            register_button = st.form_submit_button("注册")
            
            if register_button:
                if not new_username or not new_password:
                    st.error("用户名和密码不能为空")
                elif new_password != confirm_password:
                    st.error("两次输入的密码不一致")
                elif not validate_email(email):
                    st.error("邮箱格式不正确")
                else:
                    valid_password, msg = validate_password(new_password)
                    if not valid_password:
                        st.error(msg)
                    else:
                        success, msg = register_user(new_username, new_password, email)
                        if success:
                            st.success(msg)
                            st.info("请切换到登录选项卡进行登录")
                        else:
                            st.error(msg)
    
    # 添加说明信息
    st.markdown("---")
    st.markdown("### 系统说明")
    st.markdown("""
    本系统是基于Streamlit框架开发的科比投篮数据可视化分析系统，提供以下功能：
    
    1. 数据预处理与可视化展示
    2. 投篮位置分析
    3. 进攻方式分析
    4. 投篮命中率分析
    5. 投篮命中率预测
    """)
    
    # 返回登录状态
    return st.session_state.get('logged_in', False)

def logout():
    """
    退出登录
    """
    # 清除会话状态
    st.session_state.logged_in = False
    st.session_state.username = None
    st.session_state.user_role = None
    # 重新加载页面
    st.experimental_rerun() 