import pymysql
import hashlib
import streamlit as st

# 数据库连接配置
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '123456',
    'charset': 'utf8mb4',
    'cursorclass': pymysql.cursors.DictCursor
}

def init_database():
    """
    初始化数据库，创建用户表
    """
    try:
        print("正在连接数据库...")
        # 连接数据库
        connection = pymysql.connect(
            host=DB_CONFIG['host'],
            user=DB_CONFIG['user'],
            password=DB_CONFIG['password'],
            charset=DB_CONFIG['charset'],
            cursorclass=DB_CONFIG['cursorclass']
        )
        
        print("连接成功，正在初始化数据库...")
        
        with connection.cursor() as cursor:
            # 创建数据库（如果不存在）
            database_name = 'kobe_analysis'
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS {database_name} DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
            print(f"数据库 '{database_name}' 创建成功")
            
            # 使用数据库
            cursor.execute(f"USE {database_name}")
            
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
            print("用户表创建成功")
            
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
                print("管理员账号创建成功")
            else:
                print("管理员账号已存在")
            
            # 提交事务
            connection.commit()
            
        print("数据库初始化完成！")
        return True
    except Exception as e:
        print(f"初始化数据库失败: {e}")
        return False
    finally:
        if 'connection' in locals() and connection.open:
            connection.close()

if __name__ == "__main__":
    init_database() 