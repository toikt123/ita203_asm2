import base64
import hashlib
import hmac
import json
import os
import random
import smtplib
import time
from datetime import datetime, timedelta
from email.mime.text import MIMEText
from typing import Optional

from fastapi import Depends, HTTPException, Request
from fastapi.security import APIKeyHeader
from sqlalchemy.orm import Session

import models
from database import get_db

SECRET_KEY = os.getenv("SECRET_KEY", "ita203-asm2-super-secret-key-2026")
APP_API_KEY = os.getenv("APP_API_KEY", "ita203-secret-api-key")
COOKIE_NAME = "ita203_session"
TOKEN_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 ngày

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


# ==========================================
# 1. MÃ HÓA & KIỂM TRA MẬT KHẨU (PBKDF2-SHA256)
# ==========================================
def hash_password(password: str, salt: Optional[str] = None) -> str:
    if not salt:
        salt = os.urandom(16).hex()
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"{salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    if not stored_hash or "$" not in stored_hash:
        return False
    salt, expected_hex = stored_hash.split("$", 1)
    candidate = hash_password(password, salt).split("$", 1)[1]
    return hmac.compare_digest(candidate, expected_hex)


# ==========================================
# 2. STATELESS SIGNED TOKEN (TƯƠNG THÍCH SERVERLESS VERCEL)
# ==========================================
def create_session_token(user: models.User) -> str:
    payload = {
        "uid": user.id,
        "sub": user.username,
        "role": user.role,
        "exp": int(time.time()) + TOKEN_TTL_SECONDS,
    }
    payload_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    b64_payload = base64.urlsafe_b64encode(payload_bytes).decode("utf-8").rstrip("=")
    sig = hmac.new(SECRET_KEY.encode("utf-8"), b64_payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{b64_payload}.{sig}"


def decode_session_token(token: str) -> Optional[dict]:
    if not token or "." not in token:
        return None
    try:
        b64_payload, sig = token.rsplit(".", 1)
        expected_sig = hmac.new(
            SECRET_KEY.encode("utf-8"), b64_payload.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return None
        padding = "=" * (-len(b64_payload) % 4)
        payload = json.loads(base64.urlsafe_b64decode(b64_payload + padding).decode("utf-8"))
        if payload.get("exp", 0) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def get_current_user_optional(request: Request, db: Session = Depends(get_db)) -> Optional[models.User]:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:].strip()
    payload = decode_session_token(token) if token else None
    if not payload:
        return None
    return db.query(models.User).filter(models.User.id == payload.get("uid")).first()


def require_api_key_or_user(
    request: Request,
    api_key: Optional[str] = Depends(api_key_header),
    db: Session = Depends(get_db),
):
    """Cho phép gọi API nếu gửi đúng header X-API-Key HOẶC đã đăng nhập trên giao diện Web."""
    if api_key and hmac.compare_digest(api_key, APP_API_KEY):
        return {"auth_type": "api_key", "actor": "api_client"}

    user = get_current_user_optional(request, db)
    if user:
        return {"auth_type": "session", "actor": user.username}

    raise HTTPException(
        status_code=403,
        detail="Forbidden: Cần cung cấp header X-API-Key hợp lệ hoặc đăng nhập hệ thống.",
    )


def verify_strict_api_key(api_key: Optional[str] = Depends(api_key_header)) -> str:
    """Xác thực bắt buộc bằng X-API-Key theo chuẩn Y4 / Lab 8."""
    if not api_key or not hmac.compare_digest(api_key, APP_API_KEY):
        raise HTTPException(status_code=403, detail="Forbidden: X-API-Key không hợp lệ hoặc bị thiếu.")
    return api_key


# ==========================================
# 3. QUÊN MẬT KHẨU & GỬI MÃ OTP KHÔI PHỤC
# ==========================================
def generate_password_reset_otp(db: Session, identifier: str) -> tuple[Optional[models.User], Optional[str], bool]:
    """
    Tạo mã OTP 6 chữ số có hiệu lực 15 phút cho username hoặc email.
    Trả về (user, otp_code, sent_via_smtp).
    """
    clean_id = identifier.strip()
    user = (
        db.query(models.User)
        .filter((models.User.email == clean_id) | (models.User.username == clean_id))
        .first()
    )
    if not user:
        return None, None, False

    otp_code = f"{random.randint(100000, 999999)}"
    user.reset_code = otp_code
    user.reset_expires = datetime.now() + timedelta(minutes=15)
    db.commit()
    db.refresh(user)

    sent_smtp = try_send_reset_email(user.email, user.full_name, otp_code)
    return user, otp_code, sent_smtp


def try_send_reset_email(to_email: str, full_name: str, otp_code: str) -> bool:
    """Gửi email OTP thật nếu cấu hình SMTP trong .env; ngược lại trả False để bật chế độ Demo OTP trên Web."""
    smtp_host = os.getenv("SMTP_HOST", "").strip()
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = os.getenv("SMTP_PASS", "").strip()
    smtp_port = int(os.getenv("SMTP_PORT", "587"))

    if not (smtp_host and smtp_user and smtp_pass):
        return False

    try:
        body = (
            f"Xin chào {full_name},\n\n"
            f"Mã OTP khôi phục mật khẩu hệ thống Quản lý Đơn hàng AI (ITA203) của bạn là: {otp_code}\n"
            f"Mã có hiệu lực trong vòng 15 phút.\n\n"
            f"Trân trọng,\nHệ thống ITA203 Smart Order AI"
        )
        msg = MIMEText(body, "plain", "utf-8")
        msg["Subject"] = f"[ITA203] Mã OTP khôi phục mật khẩu: {otp_code}"
        msg["From"] = smtp_user
        msg["To"] = to_email

        with smtplib.SMTP(smtp_host, smtp_port, timeout=8) as server:
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.sendmail(smtp_user, [to_email], msg.as_string())
        return True
    except Exception:
        return False


def reset_password_with_otp(db: Session, identifier: str, otp_code: str, new_password: str) -> tuple[bool, str]:
    clean_id = identifier.strip()
    user = (
        db.query(models.User)
        .filter((models.User.email == clean_id) | (models.User.username == clean_id))
        .first()
    )
    if not user:
        return False, "Không tìm thấy tài khoản với Email hoặc Tên đăng nhập này."
    if not user.reset_code or user.reset_code != otp_code.strip():
        return False, "Mã xác thực OTP không chính xác."
    if not user.reset_expires or user.reset_expires < datetime.now():
        return False, "Mã OTP đã hết hạn (quá 15 phút). Vui lòng yêu cầu mã mới."

    user.password_hash = hash_password(new_password)
    user.reset_code = None
    user.reset_expires = None
    db.commit()
    return True, "Đặt lại mật khẩu thành công! Bạn có thể đăng nhập bằng mật khẩu mới."
