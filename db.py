"""
SQLite DB for RBAC: users, sessions, audit_log.
Creates tables and default users if missing.
"""

import os
import sqlite3
from datetime import datetime
from contextlib import contextmanager

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
# Direct path to the DATABASE folder in the project root
DB_PATH = os.path.abspath(os.path.join(BACKEND_DIR, '..', '..', '..', 'DATABASE', 'lungai.db'))
# Check if directory exists, if not, fallback safely to local backend dir
if not os.path.exists(os.path.dirname(DB_PATH)):
    DB_PATH = os.path.join(BACKEND_DIR, 'lungai.db')


@contextmanager
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    """Create tables and seed default users if not exist."""
    with get_db() as conn:
        c = conn.cursor()

        # Users: id, username, password_hash, role, created_at
        c.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('admin','doctor','user')),
                created_at TEXT NOT NULL
            )
        """)

        # Sessions: token -> user_id (for auth)
        c.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)

        # Audit log: who, when, what
        c.execute("""
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                username TEXT NOT NULL,
                role TEXT NOT NULL,
                action_type TEXT NOT NULL,
                details TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_log(created_at)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_audit_role ON audit_log(role)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_audit_action ON audit_log(action_type)")

        # Seed default users (password = 'admin123', 'doctor123', 'user123')
        from werkzeug.security import generate_password_hash
        now = datetime.utcnow().isoformat() + 'Z'
        defaults = [
            ('admin', 'admin123', 'admin'),
            ('doctor', 'doctor123', 'doctor'),
            ('user', 'user123', 'user'),
        ]
        for username, plain_password, role in defaults:
            c.execute("SELECT id FROM users WHERE username = ?", (username,))
            if c.fetchone() is None:
                c.execute(
                    "INSERT INTO users (username, password_hash, role, created_at) VALUES (?,?,?,?)",
                    (username, generate_password_hash(plain_password), role, now)
                )


def get_user_by_username(username):
    """Return user row (id, username, password_hash, role) or None."""
    with get_db() as conn:
        c = conn.cursor()
        c.execute("SELECT id, username, password_hash, role, created_at FROM users WHERE username = ?", (username,))
        row = c.fetchone()
        return dict(row) if row else None


def get_user_by_id(user_id):
    with get_db() as conn:
        c = conn.cursor()
        c.execute("SELECT id, username, password_hash, role, created_at FROM users WHERE id = ?", (user_id,))
        row = c.fetchone()
        return dict(row) if row else None


def list_users():
    """List all users (id, username, role, created_at) — no password."""
    with get_db() as conn:
        c = conn.cursor()
        c.execute("SELECT id, username, role, created_at FROM users ORDER BY id")
        return [dict(r) for r in c.fetchall()]


def create_session(user_id):
    """Create a session for user_id; returns token."""
    import secrets
    token = secrets.token_urlsafe(32)
    now = datetime.utcnow().isoformat() + 'Z'
    with get_db() as conn:
        c = conn.cursor()
        c.execute("INSERT INTO sessions (token, user_id, created_at) VALUES (?,?,?)", (token, user_id, now))
    return token


def get_user_by_token(token):
    """Return user dict (id, username, role) if token valid, else None."""
    if not token:
        return None
    with get_db() as conn:
        c = conn.cursor()
        c.execute(
            "SELECT u.id, u.username, u.role FROM sessions s JOIN users u ON s.user_id = u.id WHERE s.token = ?",
            (token,)
        )
        row = c.fetchone()
        return dict(row) if row else None


def delete_session(token):
    if not token:
        return
    with get_db() as conn:
        c = conn.cursor()
        c.execute("DELETE FROM sessions WHERE token = ?", (token,))


def log_activity(user_id, username, role, action_type, details=None):
    now = datetime.utcnow().isoformat() + 'Z'
    with get_db() as conn:
        c = conn.cursor()
        c.execute(
            "INSERT INTO audit_log (user_id, username, role, action_type, details, created_at) VALUES (?,?,?,?,?,?)",
            (user_id, username, role, action_type, details or '', now)
        )


def clear_activity_logs():
    with get_db() as conn:
        conn.execute("DELETE FROM audit_log")


def get_activity_logs(role=None, date_from=None, date_to=None, user_name=None, action_type=None, limit=500):
    """Return list of audit log rows with optional filters."""
    with get_db() as conn:
        c = conn.cursor()
        q = """
            SELECT id, user_id, username, role, action_type, details, created_at
            FROM audit_log
            WHERE 1=1
        """
        params = []
        if role:
            q += " AND role = ?"
            params.append(role)
        if date_from:
            q += " AND created_at >= ?"
            params.append(date_from)
        if date_to:
            q += " AND created_at <= ?"
            params.append(date_to)
        if user_name:
            q += " AND username LIKE ?"
            params.append('%' + user_name + '%')
        if action_type:
            q += " AND action_type = ?"
            params.append(action_type)
        q += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        c.execute(q, params)
        return [dict(r) for r in c.fetchall()]


def get_admin_stats():
    """Counts for admin dashboard: total_users, doctors, users (role=user), total_actions, recent_actions (last 24h)."""
    with get_db() as conn:
        c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM users")
        total_users = c.fetchone()[0]
        c.execute("SELECT COUNT(*) FROM users WHERE role = 'doctor'")
        doctors = c.fetchone()[0]
        c.execute("SELECT COUNT(*) FROM users WHERE role = 'user'")
        users_count = c.fetchone()[0]
        c.execute("SELECT COUNT(*) FROM audit_log")
        total_actions = c.fetchone()[0]
        # Last 24 hours (ISO format comparison works for our format)
        from datetime import timedelta
        yesterday = (datetime.utcnow() - timedelta(hours=24)).isoformat() + 'Z'
        c.execute("SELECT COUNT(*) FROM audit_log WHERE created_at >= ?", (yesterday,))
        recent_actions = c.fetchone()[0]
        return {
            'total_users': total_users,
            'doctors': doctors,
            'users': users_count,
            'total_actions': total_actions,
            'recent_actions': recent_actions,
        }
