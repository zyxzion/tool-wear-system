"""轻量鉴权：PBKDF2 哈希存密码，HMAC 签名做令牌，不额外引库。"""
import base64, hashlib, hmac, json, os, time
from .config import SECRET_KEY, TOKEN_TTL_HOURS


def hash_password(password: str, salt: str = None) -> str:
    salt = salt or os.urandom(8).hex()
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 100_000)
    return f"{salt}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt, _ = stored.split("$", 1)
    except ValueError:
        return False
    return hmac.compare_digest(hash_password(password, salt), stored)


def create_token(user_id: int, username: str, role: str) -> str:
    payload = {"uid": user_id, "username": username, "role": role,
               "exp": time.time() + TOKEN_TTL_HOURS * 3600}
    raw = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()
    sig = hmac.new(SECRET_KEY.encode(), raw.encode(), hashlib.sha256).hexdigest()
    return f"{raw}.{sig}"


def parse_token(token: str):
    try:
        raw, sig = token.split(".", 1)
        expect = hmac.new(SECRET_KEY.encode(), raw.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expect):
            return None
        payload = json.loads(base64.urlsafe_b64decode(raw.encode()))
        if payload.get("exp", 0) < time.time():
            return None
        return payload
    except Exception:
        return None
