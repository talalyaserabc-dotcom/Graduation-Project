"""
Auth helpers: verify password, create/validate session token.
Token is sent in Authorization: Bearer <token>
"""

from werkzeug.security import check_password_hash
import db


def verify_login(username, password):
    """
    If credentials valid, return user dict (id, username, role).
    Else return None.
    """
    u = db.get_user_by_username(username)
    if not u:
        print("[AUTH] User not found: %r" % username)
        return None
    ok = check_password_hash(u['password_hash'], password)
    if not ok:
        print("[AUTH] Wrong password for user: %r" % username)
        return None
    return {'id': u['id'], 'username': u['username'], 'role': u['role']}


def login_user(username, password):
    """
    Verify and create session. Returns (user_dict, token) or (None, None).
    """
    user = verify_login(username, password)
    if not user:
        return None, None
    token = db.create_session(user['id'])
    return user, token


def get_current_user(request):
    """
    Get current user from request Authorization header.
    Returns user dict (id, username, role) or None.
    """
    auth = request.headers.get('Authorization')
    if not auth or not auth.startswith('Bearer '):
        return None
    token = auth[7:].strip()
    return db.get_user_by_token(token)


def logout_user(token):
    """Invalidate session."""
    db.delete_session(token)
