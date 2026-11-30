"""
Flask backend for Lung X-Ray Classifier
Endpoints:
  GET  /health           → API health check
  GET  /api/debug/auth-check → debug auth/DB (no auth)
  GET/POST /api/auth/login  → login (POST: username, password) → { user, token }
  POST /api/auth/logout  → logout (Authorization: Bearer token)
  GET  /api/auth/me      → current user (Authorization: Bearer token)
  GET  /api/admin/stats  → admin stats (admin only)
  GET  /api/admin/activity → audit logs with filters (admin only)
  POST /api/admin/activity/clear → clear all audit logs (admin only)
  GET  /api/admin/users  → list users (admin only)
  POST /api/activity     → log page view (auth required)
  POST /predict         → single image + Grad-CAM (auth required)
  POST /batch           → batch classification (auth required, doctor/admin only)
  POST /report          → LLM report (auth required)
  POST /chat            → DataGPT chat (auth required)
"""

import io
import os
import base64
import zipfile
import traceback
import logging

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

from preprocess import preprocess_image, allowed_file, should_flag_as_non_chest_xray
from model import predict
from gradcam import generate_gradcam
from llm_report import get_medical_report
from envutil import get_groq_api_key, get_groq_model
import db
from auth import get_current_user, login_user, logout_user, verify_login

# ── Paths ─────────────────────────────────────────────────────────────────────
BACKEND_DIR  = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BACKEND_DIR, '..', 'frontend')

# Load SOURCE/Full Code/.env so GROQ_API_KEY works locally (see .env.example).
try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(os.path.dirname(BACKEND_DIR), '.env'))
except ImportError:
    pass

# ── App setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder=None)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'lungai-rbac-dev-secret-change-in-production')
CORS(app, supports_credentials=True)

# Load weights at startup so the first /predict does not hit proxy timeouts (e.g. Render 502).
try:
    from model import load_model
    load_model()
    log.info('[STARTUP] ML model loaded')
except Exception:
    log.exception('[STARTUP] ML model load failed')
    raise

_gk = get_groq_api_key()
if _gk:
    log.info(
        '[STARTUP] GROQ_API_KEY present (len=%s, gsk_prefix=%s)',
        len(_gk),
        str(_gk.startswith('gsk_')),
    )
else:
    log.info('[STARTUP] GROQ_API_KEY not set — DataGPT / LLM report need a key in environment')

# No upload size limit (leave open for large batch ZIPs)
app.config['MAX_CONTENT_LENGTH'] = None


@app.after_request
def _disable_frontend_cache(resp):
    """
    Prevent stale JS/CSS/HTML from older runs.
    This project is actively iterated in development and stale cached app.js
    can keep old non-xray logic in the browser.
    """
    p = request.path or ''
    frontend_paths = ('/', '/index.html', '/dashboard.html', '/batch.html', '/login.html', '/admin.html')
    if request.method == 'GET' and (
        p in frontend_paths or p.startswith('/js/') or p.startswith('/css/')
    ):
        resp.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        resp.headers['Pragma'] = 'no-cache'
        resp.headers['Expires'] = '0'
    return resp

# Init DB and default users on first import
try:
    db.init_db()
    print("[STARTUP] DB initialized")
    # Quick check: can we find admin and verify password?
    u = verify_login('admin', 'admin123')
    print("[STARTUP] Test login admin/admin123: %s" % ('OK' if u else 'FAIL'))
except Exception as e:
    log.exception("DB init failed: %s", e)
    print("[STARTUP] DB init error: %s" % e)


def _require_auth():
    """Return (user, None) or (None, error_response)."""
    user = get_current_user(request)
    if not user:
        return None, (jsonify({'error': 'Unauthorized', 'code': 'auth_required'}), 401)
    return user, None


def _require_admin():
    """Return (user, None) or (None, error_response)."""
    user, err = _require_auth()
    if err:
        return None, err
    if user.get('role') != 'admin':
        return None, (jsonify({'error': 'Forbidden', 'code': 'admin_required'}), 403)
    return user, None


# ── Safety Gate Constants ───────────────────────────────────────────────────
MIN_DIAGNOSTIC_CONFIDENCE = 75.0
MIN_CONFIDENCE_MARGIN     = 15.0


def _get_input_status(predictions, is_nonxray=False):
    """
    Returns (status, margin, top_class, top_conf)
    status: 'diagnosable' or 'review_required'
    """
    if is_nonxray:
        # If the heuristic already knows it's not an X-ray, force review
        return 'review_required', 0.0, None, 0.0

    if not predictions or len(predictions) < 2:
        return 'review_required', 0.0, None, 0.0
    
    top_conf = predictions[0]['confidence']
    second_conf = predictions[1]['confidence']
    margin = top_conf - second_conf
    
    if top_conf >= MIN_DIAGNOSTIC_CONFIDENCE and margin >= MIN_CONFIDENCE_MARGIN:
        return 'diagnosable', margin, predictions[0]['class'], top_conf
    
    return 'review_required', margin, predictions[0]['class'], top_conf


def _log(user, action_type, details=None):
    db.log_activity(user['id'], user['username'], user['role'], action_type, details)


_DEFAULT_GROQ_MODEL = 'openai/gpt-oss-120b'


def _safe_pred_detail(predictions) -> str:
    if not isinstance(predictions, list):
        return '(no scores)'
    parts = []
    for p in predictions:
        if not isinstance(p, dict):
            continue
        c = p.get('class', '?')
        try:
            conf = float(p.get('confidence', 0))
        except (TypeError, ValueError):
            conf = 0.0
        parts.append(f'{c}: {conf:.1f}%')
    return ' | '.join(parts) if parts else '(no scores)'


def _sanitize_chat_messages(messages, max_messages: int = 40) -> list:
    if not isinstance(messages, list):
        return []
    allowed = {'user', 'assistant'}
    out = []
    for m in messages[-max_messages:]:
        if not isinstance(m, dict):
            continue
        role = m.get('role')
        if role not in allowed:
            continue
        content = m.get('content')
        if content is None:
            continue
        s = str(content).strip()
        if not s:
            continue
        out.append({'role': role, 'content': s[:16000]})
    return out


def _chat_offline_reply(language: str) -> str:
    if language == 'ar':
        return (
            '**تنبيه:** خدمة المحادثة الذكية غير مفعّلة على الخادم (لم يُضبط `GROQ_API_KEY`).\n\n'
            'ما زال بإمكانك الاعتماد على **نتيجة تحليل الأشعة** أعلاه (تصنيف النموذج وخريطة الاهتمام). '
            'لتفعيل DataGPT بالكامل: أضف مفتاح Groq في متغيرات البيئة على الاستضافة (مثل Render) ثم أعد النشر.\n\n'
            '_هذه الأداة للدعم فقط وليست بديلاً عن طبيب._'
        )
    return (
        '**Notice:** AI chat is not enabled on the server (`GROQ_API_KEY` is not set).\n\n'
        'You can still use the **X-ray analysis** above (model labels + heatmap). '
        'To enable DataGPT: add a Groq API key in your host environment (e.g. Render) and redeploy.\n\n'
        '_For decision support only — not a substitute for a clinician._'
    )


def _chat_groq_failed_reply(language: str, err: str) -> str:
    e = (err or '').lower()
    if '401' in e or 'invalid_api_key' in e or 'invalid api key' in e:
        if language == 'ar':
            return (
                '**Groq رفض المفتاح (401 — Invalid API Key).**\n\n'
                'جرّب بالترتيب:\n'
                '1. من https://console.groq.com/keys أنشئ **مفتاحاً جديداً** (انسخه كاملاً، يبدأ عادةً بـ `gsk_`).\n'
                '2. في Render → Environment → `GROQ_API_KEY`: الصق المفتاح **بدون مسافات زائدة** في البداية أو النهاية، ثم **Save**.\n'
                '3. نفّذ **Manual Deploy** (أو انتظر إعادة النشر) حتى تُحمَّل المتغيرات.\n\n'
                '_تحليل الصورة (EfficientNet) لا يعتمد على Groq؛ الدردشة والتقرير النصي فقط يحتاجان المفتاح._'
            )
        return (
            '**Groq rejected the API key (401 — Invalid API Key).**\n\n'
            'Try this:\n'
            '1. Create a **new key** at https://console.groq.com/keys (full string, usually starts with `gsk_`).\n'
            '2. In Render → Environment → `GROQ_API_KEY`: paste with **no leading/trailing spaces**, **Save**.\n'
            '3. **Redeploy** the service so the new env is applied.\n\n'
            '_X-ray scoring does not use Groq; only chat/PDF text does._'
        )
    short = (err or 'unknown')[:400].replace('`', "'")
    if language == 'ar':
        return (
            'تعذّر إكمال الرد من خدمة الذكاء الاصطناعي. جرّب مرة أخرى بعد قليل.\n\n'
            f'تفاصيل: {short}\n\n'
            '_تحقق من المفتاح ومن أن `GROQ_MODEL` موديل مدعوم في Groq._'
        )
    return (
        'The AI service could not complete this reply. Please try again shortly.\n\n'
        f'Details: {short}\n\n'
        '_Check your API key and that `GROQ_MODEL` is a supported Groq model._'
    )


# ── Health check ─────────────────────────────────────────────────────────────
@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'message': 'Backend is running ✅'})


@app.route('/api/debug/auth-check', methods=['GET'])
def debug_auth_check():
    """لتشخيص مشكلة الدخول: يعرض مسار قاعدة البيانات ونتيجة فحص admin/admin123"""
    try:
        db_path = os.path.abspath(db.DB_PATH)
        exists = os.path.isfile(db_path)
        user = db.get_user_by_username('admin')
        has_admin = user is not None
        pwd_ok = False
        if user:
            from werkzeug.security import check_password_hash
            pwd_ok = check_password_hash(user['password_hash'], 'admin123')
        return jsonify({
            'db_path': db_path,
            'db_exists': exists,
            'admin_in_db': has_admin,
            'admin_password_ok': pwd_ok,
            'login_should_work': has_admin and pwd_ok,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── Auth ─────────────────────────────────────────────────────────────────────
@app.route('/api/auth/login', methods=['GET', 'OPTIONS', 'POST'])
def api_login():
    if request.method == 'OPTIONS':
        return '', 204
    if request.method == 'GET':
        return jsonify({'message': 'استخدم POST لتسجيل الدخول', 'usage': 'POST with JSON {username, password}'}), 200
    data = request.get_json(silent=True) or {}
    username = (data.get('username') or '').strip()
    password = data.get('password') or ''
    print("[LOGIN] Request received: username=%r password_len=%d" % (username, len(password) if password else 0))
    if not username or not password:
        print("[LOGIN] Reject: missing username or password")
        return jsonify({'error': 'username and password required'}), 400
    user, token = login_user(username, password)
    if not user:
        print("[LOGIN] FAILED for username=%r (user not in DB or wrong password)" % username)
        return jsonify({'error': 'Invalid username or password'}), 401
    print("[LOGIN] OK: user=%s role=%s" % (user['username'], user['role']))
    _log(user, 'login', 'User logged in')
    return jsonify({
        'user': {'id': user['id'], 'username': user['username'], 'role': user['role']},
        'token': token,
    })


@app.route('/api/auth/logout', methods=['POST'])
def api_logout():
    auth = request.headers.get('Authorization')
    token = auth[7:].strip() if auth and auth.startswith('Bearer ') else None
    user = get_current_user(request)
    if user:
        _log(user, 'logout', '')
    logout_user(token)
    return jsonify({'ok': True})


@app.route('/api/auth/me', methods=['GET'])
def api_me():
    user, err = _require_auth()
    if err:
        return err[0], err[1]
    return jsonify({'user': {'id': user['id'], 'username': user['username'], 'role': user['role']}})


# ── Admin (admin only) ───────────────────────────────────────────────────────
@app.route('/api/admin/stats', methods=['GET'])
def api_admin_stats():
    _, err = _require_admin()
    if err:
        return err[0], err[1]
    return jsonify(db.get_admin_stats())


@app.route('/api/admin/activity/clear', methods=['POST'])
def api_admin_clear_activity():
    _, err = _require_admin()
    if err:
        return err[0], err[1]
    db.clear_activity_logs()
    return jsonify({'status': 'ok', 'message': 'Activity logs cleared'})


@app.route('/api/admin/activity', methods=['GET'])
def api_admin_activity():
    _, err = _require_admin()
    if err:
        return err[0], err[1]
    role = request.args.get('role')
    date_from = request.args.get('date_from')
    date_to = request.args.get('date_to')
    user_name = request.args.get('user_name')
    action_type = request.args.get('action_type')
    limit = min(int(request.args.get('limit', 500)), 1000)
    rows = db.get_activity_logs(role=role, date_from=date_from, date_to=date_to,
                                user_name=user_name, action_type=action_type, limit=limit)
    return jsonify({'logs': rows})


@app.route('/api/admin/users', methods=['GET'])
def api_admin_users():
    _, err = _require_admin()
    if err:
        return err[0], err[1]
    return jsonify({'users': db.list_users()})


# ── Activity log (any authenticated user can log page view) ─────────────────────
@app.route('/api/activity', methods=['POST'])
def api_activity():
    """Log a simple action (e.g. view_dashboard, view_batch, view_analyze)."""
    user, err = _require_auth()
    if err:
        return err[0], err[1]
    data = request.get_json(silent=True) or {}
    action = (data.get('action') or '').strip() or 'view'
    _log(user, action, '')
    return jsonify({'ok': True})


# ── LLM Medical Report ────────────────────────────────────────────────────────
@app.route('/report', methods=['POST'])
def medical_report():
    user, err = _require_auth()
    if err:
        return err[0], err[1]
    data = request.get_json(silent=True) or {}
    top_class   = data.get('top_class', '')
    confidence  = float(data.get('confidence', 0))
    predictions = data.get('predictions', [])
    language    = data.get('language', 'ar')   # 'ar' or 'en'

    if not top_class:
        return jsonify({'error': 'top_class is required'}), 400

    # Safety Gate: Reject if input was flagged for review
    input_status = data.get('input_status', 'diagnosable')
    if input_status == 'review_required':
        return jsonify({
            'error': 'PDF report is not available because the model could not reliably classify this image.',
            'code': 'safety_gate_rejection'
        }), 400

    report_text, err = get_medical_report(top_class, confidence, predictions, language)
    if err:
        return jsonify({'report': None, 'error': err}), 500

    _log(user, 'report', f'Report for {top_class}')
    return jsonify({'report': report_text, 'error': None})


# ── AI Doctor Chat ─────────────────────────────────────────────────────────────
@app.route('/chat', methods=['POST'])
def ai_chat():
    user, err = _require_auth()
    if err:
        return err[0], err[1]
    data = request.get_json(silent=True) or {}
    raw_messages = data.get('messages', [])
    context = data.get('context', {}) if isinstance(data.get('context'), dict) else {}
    language = data.get('language', 'ar')
    if language not in ('ar', 'en'):
        language = 'ar'

    messages = _sanitize_chat_messages(raw_messages)
    if not messages:
        empty = 'اكتب سؤالاً ثم اضغط إرسال.' if language == 'ar' else 'Type a question, then press send.'
        return jsonify({'reply': empty, 'error': None}), 200

    top_class = context.get('top_class', '') or ''
    try:
        confidence = float(context.get('confidence', 0))
    except (TypeError, ValueError):
        confidence = 0.0
    predictions = context.get('predictions', [])
    pred_text = _safe_pred_detail(predictions)

    CLASS_NAMES = {
        'Normal':          {'ar': 'رئة طبيعية',            'en': 'Normal Lungs'},
        'Lung_Opacity':    {'ar': 'ضبابية الرئة',          'en': 'Lung Opacity'},
        'Viral Pneumonia': {'ar': 'التهاب رئوي فيروسي',   'en': 'Viral Pneumonia'},
    }
    cls_name = CLASS_NAMES.get(top_class, {}).get(language, top_class or '?')

    system_prompt = f"""You are DataGPT, a medical AI assistant specialized in pulmonology and respiratory diseases.

Patient Chest X-Ray Analysis:
- Diagnosis: {cls_name} / {CLASS_NAMES.get(top_class, {}).get('ar', top_class)} (Confidence: {confidence:.1f}%)
- Details: {pred_text}

STRICT INSTRUCTIONS:
1. LANGUAGE: Detect the language of the user's message and reply in EXACTLY that language.
   - Arabic message → reply in Arabic
   - English message → reply in English
   - Mixed → use the dominant language

2. RESPONSE LENGTH: Match your response length to the complexity of the question.
   - Simple greeting (e.g. "hi", "أهلا") → reply with a short friendly greeting (1-2 sentences max)
   - Simple yes/no question → answer briefly
   - Detailed medical question → provide a thorough, organized response using Markdown (headings, tables, lists)

3. NEVER volunteer unsolicited medical advice or long explanations unless the user specifically asks.

4. When relevant, use Markdown: **bold**, ## headings, tables, bullet lists.

5. Always remind the user this is a decision-support tool when giving medical advice."""

    groq_key = get_groq_api_key()
    groq_model = get_groq_model(_DEFAULT_GROQ_MODEL)
    if not groq_key:
        return jsonify({'reply': _chat_offline_reply(language), 'error': None, 'mode': 'offline'}), 200

    try:
        from groq import Groq
        client = Groq(api_key=groq_key)
        full_messages = [{'role': 'system', 'content': system_prompt}] + messages
        response = client.chat.completions.create(
            model=groq_model,
            messages=full_messages,
            max_tokens=800,
            temperature=0.7,
        )
        choice = response.choices[0]
        raw_reply = getattr(choice.message, 'content', None) or ''
        reply = str(raw_reply).strip()
        if not reply:
            reply = (
                'لم يُرجع النموذج نصاً. أعد صياغة السؤال وحاول مرة أخرى.'
                if language == 'ar'
                else 'The model returned no text. Try rephrasing your question.'
            )
        _log(user, 'chat', 'DataGPT message')
        return jsonify({'reply': reply, 'error': None})
    except Exception as e:
        log.exception('Groq /chat failed: %s', e)
        return jsonify({
            'reply': _chat_groq_failed_reply(language, str(e)),
            'error': None,
            'mode': 'error',
        }), 200


# ── Single image prediction ───────────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict_single():
    user, err = _require_auth()
    if err:
        return err[0], err[1]
    if 'image' not in request.files:
        return jsonify({'error': 'No image field in request.'}), 400

    file = request.files['image']
    if not file or not file.filename:
        return jsonify({'error': 'Empty file received.'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'Unsupported file type. Use PNG, JPG, or JPEG.'}), 415

    try:
        image_bytes = file.read()
        tensor, pil_img = preprocess_image(image_bytes)

        predictions = predict(tensor)
        
        is_nonxray, screen_dbg = should_flag_as_non_chest_xray(pil_img, predictions)
        status, margin, top_cls, top_conf = _get_input_status(predictions, is_nonxray=is_nonxray)
        
        # Only generate Grad-CAM if diagnosable
        gradcam_b64 = None
        if status == 'diagnosable':
            gradcam_b64 = generate_gradcam(tensor, pil_img, class_idx=None)

        log.info(
            "[predict] user=%s file=%s screening=%s status=%s margin=%.1f",
            user.get('username'),
            file.filename,
            screen_dbg,
            status,
            margin
        )

        if status == 'diagnosable':
            _log(
                user,
                'predict',
                f"{file.filename} | {top_cls} | {top_conf:.2f}% | margin: {margin:.1f}",
            )
        else:
            # Traceable log for rejected inputs
            _log(
                user,
                'review_required',
                f"{file.filename} | flagged | {top_cls} | {top_conf:.2f}% | margin: {margin:.1f}",
            )

        return jsonify({
            'predictions':      predictions,
            'top_class':        top_cls,
            'top_confidence':   top_conf,
            'confidence_margin': round(margin, 2),
            'input_status':     status,
            'gradcam':          gradcam_b64,
            'is_nonxray':       is_nonxray,
            'display_label':    "Unable to reliably classify this image" if status == 'review_required' else top_cls
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500


# ── Batch prediction ──────────────────────────────────────────────────────────
@app.route('/batch', methods=['POST'])
def predict_batch():
    user, err = _require_auth()
    if err:
        return err[0], err[1]
    if user.get('role') not in ('admin', 'doctor'):
        return jsonify({'error': 'Forbidden: Batch analysis is allowed for Doctor or Admin only.', 'code': 'role_required'}), 403
    results = []

    # ── Case 1: ZIP file ──────────────────────────────────────────────────
    if 'zip' in request.files:
        zfile = request.files['zip']
        try:
            with zipfile.ZipFile(io.BytesIO(zfile.read()), 'r') as zf:
                names = [
                    n for n in zf.namelist()
                    if not n.startswith('__MACOSX') and allowed_file(n)
                ]
                if not names:
                    return jsonify({'error': 'ZIP contains no supported image files.'}), 400
                for name in names:
                    img_bytes = zf.read(name)
                    results.append(_process_single(name.split('/')[-1], img_bytes))
        except zipfile.BadZipFile:
            return jsonify({'error': 'Invalid or corrupted ZIP file.'}), 400

    # ── Case 2: Multiple image files ──────────────────────────────────────
    elif 'images[]' in request.files:
        files = request.files.getlist('images[]')
        if not files:
            return jsonify({'error': 'No images provided.'}), 400
        for f in files:
            if allowed_file(f.filename):
                results.append(_process_single(f.filename, f.read()))

    else:
        return jsonify({'error': 'No files received. Send "zip" or "images[]".'}), 400

    if not results:
        return jsonify({'error': 'No valid images were processed.'}), 400

    # Build summary stats
    summary = {}
    for r in results:
        if r['top_class']:
            summary[r['top_class']] = summary.get(r['top_class'], 0) + 1

    _log(user, 'batch', f'{len(results)} images')
    return jsonify({
        'results': results,
        'total':   len(results),
        'summary': summary,
    })


# ── Helper: process one image ─────────────────────────────────────────────────
def _process_single(filename: str, image_bytes: bytes) -> dict:
    try:
        tensor, pil_img = preprocess_image(image_bytes)
        preds = predict(tensor)
        is_nonxray, _ = should_flag_as_non_chest_xray(pil_img, preds)
        
        status, margin, top_cls, top_conf = _get_input_status(preds, is_nonxray=is_nonxray)

        # Small thumbnail for gallery display in frontend
        thumb = pil_img.copy()
        thumb.thumbnail((200, 200))
        buf = io.BytesIO()
        thumb.save(buf, format='JPEG', quality=60)
        thumbnail_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')

        return {
            'filename':        filename,
            'top_class':       top_cls if status == 'diagnosable' else None,
            'top_confidence':  top_conf if status == 'diagnosable' else None,
            'confidence_margin': round(margin, 2),
            'input_status':     status,
            'all_predictions': preds,
            'thumbnail':       thumbnail_b64,
            'is_nonxray':      is_nonxray,
            'display_label':    "Unable to reliably classify this image" if status == 'review_required' else top_cls,
            'error':           None,
        }
    except Exception as e:
        return {
            'filename':        filename,
            'top_class':       None,
            'top_confidence':  None,
            'all_predictions': [],
            'thumbnail':       None,
            'error':           str(e),
        }


# ── Serve Frontend (must be after API routes so /predict, /batch, etc. are matched first)
@app.route('/')
def index():
    return send_from_directory(FRONTEND_DIR, 'index.html')

@app.route('/<path:filename>', methods=['GET', 'HEAD'])
def frontend_files(filename):
    return send_from_directory(FRONTEND_DIR, filename)


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting Lung X-Ray Classifier API on port {port}")
    print(f"Visit http://localhost:{port}/health to verify")
    app.run(debug=False, host='0.0.0.0', port=port)
