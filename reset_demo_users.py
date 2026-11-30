"""
Reset demo user passwords to admin123, doctor123, user123.
Run from backend folder: python reset_demo_users.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import db
from werkzeug.security import generate_password_hash

def main():
    db.init_db()
    with db.get_db() as conn:
        c = conn.cursor()
        users = [('admin', 'admin123'), ('doctor', 'doctor123'), ('user', 'user123')]
        for username, password in users:
            h = generate_password_hash(password)
            c.execute("UPDATE users SET password_hash = ? WHERE username = ?", (h, username))
            if c.rowcount:
                print("Updated password for", username)
            else:
                c.execute(
                    "INSERT INTO users (username, password_hash, role, created_at) VALUES (?,?,?,?)",
                    (username, h, username, '2020-01-01T00:00:00Z')
                )
                print("Created user", username)
    print("Done. You can now log in with admin/admin123, doctor/doctor123, user/user123")

if __name__ == "__main__":
    main()
