import sqlite3
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

DB_PATH = Path("data/users.db")
BACKUP_DIR = Path("data/backups")


def init_db():
    """初始化数据库"""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # 用户表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email VARCHAR(100) UNIQUE,
            username VARCHAR(50),
            password_hash VARCHAR(200),
            role VARCHAR(20) DEFAULT 'user',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # 预测记录表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            model_name VARCHAR(50),
            input_file VARCHAR(200),
            predictions TEXT,
            avg_power FLOAT,
            max_power FLOAT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    ''')

    # 系统日志表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            action VARCHAR(100),
            details TEXT,
            ip_address VARCHAR(50),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # 插入默认管理员和普通用户
    admin_exists = cursor.execute("SELECT * FROM users WHERE username='admin'").fetchone()
    if not admin_exists:
        cursor.execute('''
            INSERT INTO users (email, username, password_hash, role)
            VALUES (?, ?, ?, ?)
        ''', ('admin@example.com', 'admin', hashlib.sha256('admin123'.encode()).hexdigest(), 'admin'))

    user_exists = cursor.execute("SELECT * FROM users WHERE username='user'").fetchone()
    if not user_exists:
        cursor.execute('''
            INSERT INTO users (email, username, password_hash, role)
            VALUES (?, ?, ?, ?)
        ''', ('user@example.com', 'user', hashlib.sha256('user123'.encode()).hexdigest(), 'user'))

    conn.commit()
    conn.close()


def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


def add_user(email, username, password):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute('''
            INSERT INTO users (email, username, password_hash, role)
            VALUES (?, ?, ?, ?)
        ''', (email, username, hash_password(password), 'user'))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def verify_user(username, password):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT id, username, role FROM users 
        WHERE username=? AND password_hash=?
    ''', (username, hash_password(password)))
    user = cursor.fetchone()
    conn.close()
    return user


def get_user_by_id(user_id):
    """根据ID获取用户信息（时间转本地）"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT id, email, username, role, 
               datetime(created_at, 'localtime') as created_at
        FROM users WHERE id=?
    ''', (user_id,))
    user = cursor.fetchone()
    conn.close()
    return user


def update_user_role(user_id, role):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('UPDATE users SET role=? WHERE id=?', (role, user_id))
    conn.commit()
    conn.close()


def get_all_users():
    """获取所有用户（时间转本地）"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT id, email, username, role, 
               datetime(created_at, 'localtime') as created_at
        FROM users
    ''')
    users = cursor.fetchall()
    conn.close()
    return users


def search_users(keyword=""):
    """搜索用户（按用户名或邮箱）"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT id, email, username, role, 
               datetime(created_at, 'localtime') as created_at
        FROM users 
        WHERE username LIKE ? OR email LIKE ?
        ORDER BY created_at DESC
    ''', (f'%{keyword}%', f'%{keyword}%'))
    users = cursor.fetchall()
    conn.close()
    return users


def reset_user_password(user_id, new_password):
    """重置用户密码"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        UPDATE users SET password_hash=? WHERE id=?
    ''', (hash_password(new_password), user_id))
    conn.commit()
    conn.close()


def save_prediction(user_id, model_name, input_file, predictions, avg_power, max_power):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO predictions (user_id, model_name, input_file, predictions, avg_power, max_power)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (user_id, model_name, input_file, json.dumps(predictions), avg_power, max_power))
    conn.commit()
    conn.close()


def get_user_predictions(user_id, limit=50):
    """获取用户预测记录（时间转本地）"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT id, model_name, input_file, predictions, avg_power, max_power, 
               datetime(created_at, 'localtime') as created_at
        FROM predictions 
        WHERE user_id=? 
        ORDER BY created_at DESC 
        LIMIT ?
    ''', (user_id, limit))
    rows = cursor.fetchall()
    conn.close()

    # 转换数据类型
    result = []
    for row in rows:
        predictions = row[3]
        if isinstance(predictions, str):
            predictions = json.loads(predictions)

        avg_power = row[4]
        max_power = row[5]
        if isinstance(avg_power, bytes):
            import struct
            if len(avg_power) == 4:
                avg_power = struct.unpack('f', avg_power)[0]
            elif len(avg_power) == 8:
                avg_power = struct.unpack('d', avg_power)[0]
        if isinstance(max_power, bytes):
            import struct
            if len(max_power) == 4:
                max_power = struct.unpack('f', max_power)[0]
            elif len(max_power) == 8:
                max_power = struct.unpack('d', max_power)[0]

        result.append((
            row[0], row[1], row[2], predictions,
            float(avg_power) if avg_power else 0,
            float(max_power) if max_power else 0,
            row[6]
        ))
    return result


def delete_prediction(pred_id):
    """删除指定预测记录"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM predictions WHERE id=?", (pred_id,))
    conn.commit()
    conn.close()


def delete_all_predictions():
    """删除所有预测记录"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM predictions")
    conn.commit()
    conn.close()


def delete_old_predictions(days=90):
    """删除 days 天前的预测记录"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        DELETE FROM predictions 
        WHERE created_at < datetime('now', '-' || ? || ' days')
    ''', (days,))
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted


def get_predictions_count():
    """获取预测记录总数"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM predictions")
    count = cursor.fetchone()[0]
    conn.close()
    return count


def add_log(user_id, action, details, ip_address=""):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO logs (user_id, action, details, ip_address)
        VALUES (?, ?, ?, ?)
    ''', (user_id, action, details, ip_address))
    conn.commit()
    conn.close()


def get_logs(limit=100):
    """获取系统日志（时间转本地）"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT l.id, u.username, l.action, l.details, 
               datetime(l.created_at, 'localtime') as created_at
        FROM logs l
        LEFT JOIN users u ON l.user_id = u.id
        ORDER BY l.created_at DESC
        LIMIT ?
    ''', (limit,))
    logs = cursor.fetchall()
    conn.close()
    return logs


def backup_database():
    """备份数据库到 backup 目录"""
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_file = BACKUP_DIR / f"users_backup_{timestamp}.db"

    shutil.copy2(DB_PATH, backup_file)
    size_kb = backup_file.stat().st_size / 1024
    return backup_file, size_kb


def list_backups():
    """列出所有备份文件"""
    if not BACKUP_DIR.exists():
        return []
    backups = sorted(BACKUP_DIR.glob("*.db"), key=lambda x: x.stat().st_mtime, reverse=True)
    return backups


def restore_backup(backup_path):
    """从备份文件恢复"""
    shutil.copy2(backup_path, DB_PATH)


def delete_backup(backup_path):
    """删除备份文件"""
    backup_path.unlink()


def delete_user(user_id):
    """删除用户及其所有关联数据"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("DELETE FROM predictions WHERE user_id=?", (user_id,))
    cursor.execute("DELETE FROM logs WHERE user_id=?", (user_id,))
    cursor.execute("DELETE FROM users WHERE id=?", (user_id,))

    conn.commit()
    conn.close()


init_db()