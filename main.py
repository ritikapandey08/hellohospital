"""
main.py
───────
HelloHospital — Secure AI Care Continuity API

Endpoints:
  POST /auth/login        → receive JWT token (public)
  POST /generate          → generate WhatsApp message (protected)
  POST /extract-pdf       → extract text from PDF (protected)
  GET  /health            → server health check (public)

Security pipeline for /generate:
  1. JWT authentication (401 if missing/expired)
  2. PII masking  — raw text → tokenised text
  3. Groq LLM     — tokenised text → tokenised response
  4. PII unmasking — tokenised response → response with real values
  5. Return to frontend
"""

import os
import logging
from contextlib import asynccontextmanager

import fitz  # PyMuPDF
from dotenv import load_dotenv
from fastapi import (
    Depends, FastAPI, File, HTTPException, Request, UploadFile, status
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.security import OAuth2PasswordRequestForm
from groq import Groq
from pydantic import BaseModel, field_validator

from auth import Token, get_current_user, login_handler
from pii_masker import masker
from prompts import SYSTEM_PERSONA, build_prompt

# ── Logging ───────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("hellohospital")

load_dotenv()

# ── Groq client (initialised once at startup) ─────────────────
_groq_client: Groq = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _groq_client
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in .env")
    _groq_client = Groq(api_key=api_key)
    logger.info("Groq client initialised ✅")
    yield
    logger.info("Server shutting down.")

# ── App ───────────────────────────────────────────────────────
app = FastAPI(
    title="HelloHospital API",
    description="Secure AI care continuity — clinical notes → WhatsApp messages",
    version="2.0.0",
    lifespan=lifespan,
    # Disable auto-generated docs in production
    docs_url="/docs" if os.getenv("APP_ENV") == "development" else None,
    redoc_url=None,
)

# ── CORS ──────────────────────────────────────────────────────
allowed_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:8000,http://127.0.0.1:8000"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["POST", "GET"],
    allow_headers=["Authorization", "Content-Type"],
)


# ── Request / response models ─────────────────────────────────

class ClinicalInput(BaseModel):
    summary: str

    @field_validator("summary")
    @classmethod
    def not_empty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Clinical summary cannot be empty.")
        if len(v) > 5000:
            raise ValueError("Clinical summary is too long (max 5000 characters).")
        return v


class GenerateResponse(BaseModel):
    message: str
    pii_tokens_masked: int   # how many PII tokens were detected and masked


class HealthResponse(BaseModel):
    status: str
    version: str


# ════════════════════════════════════════════════════════════
#  ROUTES
# ════════════════════════════════════════════════════════════

# ── Public: health check ──────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["Utility"])
async def health():
    return {"status": "ok", "version": "2.0.0"}


# ── Public: serve frontend HTML ───────────────────────────────
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_frontend():
    """Serve index.html at the root URL so you only need one terminal."""
    html_path = os.path.join(os.path.dirname(__file__), "index.html")
    if not os.path.exists(html_path):
        raise HTTPException(status_code=404, detail="Frontend not found.")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


# ── Public: login ─────────────────────────────────────────────
@app.post("/auth/login", response_model=Token, tags=["Auth"])
async def login(form_data: OAuth2PasswordRequestForm = Depends()):
    """
    Exchange username + password for a JWT bearer token.
    Token is valid for JWT_EXPIRE_MINUTES (set in .env).
    """
    return await login_handler(form_data)


# ── Protected: generate WhatsApp message ──────────────────────
@app.post("/generate", response_model=GenerateResponse, tags=["Core"])
async def generate_message(
    data: ClinicalInput,
    current_user: dict = Depends(get_current_user),   # ← JWT required
):
    """
    Full secure pipeline:
      raw text → PII mask → Groq LLM → PII unmask → WhatsApp message
    """
    logger.info("Generate request from user: %s", current_user["username"])

    # ── Step 1: Mask PII ──────────────────────────────────────
    masked_text, pii_store = masker.mask(data.summary)
    logger.info("PII tokens masked: %d", len(pii_store))

    # ── Step 2: Build prompt with masked text ─────────────────
    prompt = build_prompt(masked_text)

    # ── Step 3: Call Groq LLM ─────────────────────────────────
    try:
        completion = _groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PERSONA},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.4,     # lower = more consistent outputs
            max_tokens=600,
            top_p=0.9,
        )
        llm_response = completion.choices[0].message.content
    except Exception as e:
        logger.error("Groq API error: %s", str(e))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"AI generation failed: {str(e)}",
        )

    # ── Step 4: Unmask PII in response ────────────────────────
    final_message = masker.unmask(llm_response, pii_store)

    return GenerateResponse(
        message=final_message,
        pii_tokens_masked=len(pii_store),
    )


# ── Protected: extract text from PDF ─────────────────────────
@app.post("/extract-pdf", tags=["Core"])
async def extract_pdf(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),   # ← JWT required
):
    """
    Extract raw text from a PDF clinical report.
    Text is returned to the frontend — NOT sent to the LLM here.
    PII masking happens in /generate when the user submits the extracted text.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are accepted.",
        )

    try:
        contents = await file.read()
        # Open in memory — nothing written to disk
        pdf = fitz.open(stream=contents, filetype="pdf")
        text = "\n".join(page.get_text() for page in pdf)
        pdf.close()
    except Exception as e:
        logger.error("PDF extraction error: %s", str(e))
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"PDF extraction failed: {str(e)}",
        )

    text = text.strip()
    if not text:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No text found. The PDF may be image-based (scanned). Try a text-based PDF.",
        )

    logger.info(
        "PDF extracted: %d characters, user: %s",
        len(text), current_user["username"]
    )
    return {"text": text, "characters": len(text)}
