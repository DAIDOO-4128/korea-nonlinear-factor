"""프로젝트 루트의 .env 를 환경변수로 올린다. 값은 절대 출력하지 않는다."""
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEYS = ("KRX_ID", "KRX_PW", "DART_API_KEY", "ECOS_API_KEY")


def load_env():
    f = ROOT / ".env"
    if not f.exists():
        f = ROOT / ".env.example"   # 사용자가 예시 파일에 직접 값을 채운 경우
    if f.exists():
        for line in f.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k in KEYS and v:
                os.environ[k] = v
    return {k: bool(os.environ.get(k)) for k in KEYS}


def redact(text):
    """오류 메시지 등에 섞여 나올 수 있는 인증 값을 가린다."""
    text = str(text)
    for k in KEYS:
        v = os.environ.get(k)
        if v:
            text = text.replace(v, f"<{k}>")
    return re.sub(r"(crtfc_key=)[^&\s]+", r"\1<DART_API_KEY>", text)
