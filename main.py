import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
API_SECRET_KEY = os.getenv("API_SECRET_KEY", "").strip()
ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()
]

DATA_DIR = Path(__file__).resolve().parent / "data"
HISTORY_FILE = DATA_DIR / "readings_history.json"
MAX_READINGS_PER_USER = 500
MAX_CONTEXT_READINGS = 10

TRIAGE_LABELS = {
    0: "Normal",
    1: "Warning",
    2: "Emergency",
}

SYSTEM_INSTRUCTION = """
You are an AI clinical assistant inside an ICU / vital-signs monitoring application.
Core safety rules:
1. Hardware triage is primary. Never override or contradict the provided edge_status / triage_level.
2. Never provide a definitive medical diagnosis.
3. Never prescribe medications, exact drug names, or dosages.
4. Always compare the latest reading with earlier readings when history is available, noting trends (improving, stable, worsening).
5. If any reading is Emergency (edge_status == 2) or SpO2 < 90 or HR > 130 or HR < 45, clearly urge immediate physician/ICU team review.
6. Respond strictly in the requested language ("ar" for Arabic, "en" for English). Keep formatting clean and concise.
""".strip()

app = FastAPI(
    title="ICU Monitor History & AI API",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS if ALLOWED_ORIGINS != ["*"] else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client: Optional[genai.Client] = None
if GEMINI_API_KEY:
    client = genai.Client(api_key=GEMINI_API_KEY)


def require_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    if not API_SECRET_KEY:
        return
    if not x_api_key or x_api_key != API_SECRET_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


def normalize_email(email: str) -> str:
    return email.strip().lower()


def db_enabled() -> bool:
    return bool(DATABASE_URL)


def get_pg_conn():
    return psycopg.connect(DATABASE_URL, row_factory=dict_row, connect_timeout=10)


def init_storage() -> None:
    if db_enabled():
        with get_pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS patient_readings (
                        id BIGSERIAL PRIMARY KEY,
                        user_email TEXT NOT NULL,
                        recorded_at TIMESTAMPTZ NOT NULL,
                        age INTEGER,
                        spo2 DOUBLE PRECISION NOT NULL,
                        heart_rate DOUBLE PRECISION NOT NULL,
                        temperature DOUBLE PRECISION NOT NULL,
                        edge_status INTEGER NOT NULL,
                        triage_level TEXT NOT NULL,
                        symptoms JSONB NOT NULL DEFAULT '[]'::jsonb,
                        notes TEXT
                    );
                    CREATE INDEX IF NOT EXISTS idx_patient_readings_email_time
                        ON patient_readings (user_email, recorded_at DESC);
                    """
                )
            conn.commit()
    else:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        if not HISTORY_FILE.exists():
            HISTORY_FILE.write_text("{}", encoding="utf-8")


@app.on_event("startup")
def on_startup() -> None:
    init_storage()


def load_json_history() -> dict:
    if not HISTORY_FILE.exists():
        return {}
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_json_history(data: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


class ReadingIn(BaseModel):
    user_email: str = Field(..., min_length=3)
    age: Optional[int] = Field(default=None, ge=0, le=120)
    spo2: float = Field(..., ge=0, le=100)
    heart_rate: float = Field(..., ge=0, le=300)
    temperature: float = Field(..., ge=20, le=46)
    edge_status: int = Field(..., ge=0, le=2)
    symptoms: list[str] = Field(default_factory=list)
    notes: Optional[str] = None
    recorded_at: Optional[str] = None


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    user_email: str = Field(..., min_length=3)
    message: str = Field(..., min_length=1)
    lang: Literal["en", "ar"] = "en"
    history: list[ChatTurn] = Field(default_factory=list)


def insert_reading_record(payload: ReadingIn) -> dict:
    email = normalize_email(payload.user_email)
    recorded_dt = datetime.now(timezone.utc)
    if payload.recorded_at:
        try:
            recorded_dt = datetime.fromisoformat(payload.recorded_at.replace("Z", "+00:00"))
            if recorded_dt.tzinfo is None:
                recorded_dt = recorded_dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    triage_level = TRIAGE_LABELS.get(payload.edge_status, "Unknown")

    if db_enabled():
        with get_pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO patient_readings (
                        user_email, recorded_at, age, spo2, heart_rate,
                        temperature, edge_status, triage_level, symptoms, notes
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                    RETURNING id, user_email, recorded_at, age, spo2, heart_rate,
                              temperature, edge_status, triage_level, symptoms, notes
                    """,
                    (
                        email,
                        recorded_dt,
                        payload.age,
                        payload.spo2,
                        payload.heart_rate,
                        payload.temperature,
                        payload.edge_status,
                        triage_level,
                        json.dumps(payload.symptoms, ensure_ascii=False),
                        payload.notes,
                    ),
                )
                row = cur.fetchone()
            conn.commit()
        row["recorded_at"] = row["recorded_at"].isoformat()
        return row

    data = load_json_history()
    user_list = data.get(email, [])
    record = {
        "id": len(user_list) + 1,
        "user_email": email,
        "recorded_at": recorded_dt.isoformat(),
        "age": payload.age,
        "spo2": payload.spo2,
        "heart_rate": payload.heart_rate,
        "temperature": payload.temperature,
        "edge_status": payload.edge_status,
        "triage_level": triage_level,
        "symptoms": payload.symptoms,
        "notes": payload.notes,
    }
    user_list.append(record)
    data[email] = user_list[-MAX_READINGS_PER_USER:]
    save_json_history(data)
    return record


def get_readings_records(email: str, limit: int = 20) -> list[dict]:
    norm_email = normalize_email(email)
    if db_enabled():
        with get_pg_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, user_email, recorded_at, age, spo2, heart_rate,
                           temperature, edge_status, triage_level, symptoms, notes
                    FROM patient_readings
                    WHERE user_email = %s
                    ORDER BY recorded_at DESC, id DESC
                    LIMIT %s
                    """,
                    (norm_email, limit),
                )
                rows = cur.fetchall()
        for r in rows:
            if hasattr(r["recorded_at"], "isoformat"):
                r["recorded_at"] = r["recorded_at"].isoformat()
        return rows

    data = load_json_history()
    user_list = data.get(norm_email, [])
    return list(reversed(user_list[-limit:]))


@app.get("/health")
def health() -> dict:
    storage_mode = "postgresql" if db_enabled() else "json_fallback"
    db_ok = False
    if db_enabled():
        try:
            with get_pg_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
            db_ok = True
        except Exception:
            db_ok = False
    else:
        db_ok = True

    return {
        "status": "ok",
        "storage": storage_mode,
        "db_connected": db_ok,
        "auth_enabled": bool(API_SECRET_KEY),
        "gemini_configured": bool(client),
        "gemini_model": GEMINI_MODEL,
    }


@app.post("/api/v1/readings", dependencies=[Depends(require_api_key)])
def create_reading(payload: ReadingIn) -> dict:
    try:
        record = insert_reading_record(payload)
        return {"status": "saved", "reading": record}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Storage error: {exc}") from exc


@app.get("/api/v1/readings/{user_email}", dependencies=[Depends(require_api_key)])
def list_readings(
    user_email: str,
    limit: int = Query(default=20, ge=1, le=200),
) -> dict:
    try:
        readings = get_readings_records(user_email, limit=limit)
        return {
            "user_email": normalize_email(user_email),
            "count": len(readings),
            "readings": readings,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Storage error: {exc}") from exc


@app.post("/api/v1/ai/chat", dependencies=[Depends(require_api_key)])
def chat_with_patient_history(req: ChatRequest) -> dict:
    if not client:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured")

    email = normalize_email(req.user_email)
    readings = get_readings_records(email, limit=MAX_CONTEXT_READINGS)

    context_lines = []
    for r in reversed(readings):
        symptoms_str = ", ".join(r.get("symptoms") or []) or "none"
        context_lines.append(
            f"- [{r.get('recorded_at')}] SpO2={r.get('spo2')}%, HR={r.get('heart_rate')} bpm, "
            f"Temp={r.get('temperature')} C, Status={r.get('triage_level')} ({r.get('edge_status')}), "
            f"Symptoms={symptoms_str}, Age={r.get('age')}"
        )

    history_text = "\n".join(
        f"{turn.role.upper()}: {turn.content}" for turn in req.history[-8:]
    )

    prompt = (
        f"Requested language: {req.lang}\n"
        f"Patient email: {email}\n"
        f"Recent readings (oldest to newest):\n"
        f"{chr(10).join(context_lines) if context_lines else 'No prior readings recorded.'}\n\n"
        f"Conversation history:\n{history_text if history_text else 'None'}\n\n"
        f"User question: {req.message}"
    )

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.3,
            ),
        )
        reply_text = (response.text or "").strip()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini API error: {exc}") from exc

    disclaimer = (
        "مؤشرات أولية مبنية على قياسات الهاردوير فقط وليست تشخيصاً طبياً نهائياً."
        if req.lang == "ar"
        else "Preliminary observations based on hardware readings only; not a final medical diagnosis."
    )

    return {
        "user_email": email,
        "lang": req.lang,
        "readings_used": len(readings),
        "reply": reply_text,
        "disclaimer": disclaimer,
    }