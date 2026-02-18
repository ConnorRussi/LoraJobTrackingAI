import os
import json
import time
from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from ai_service import start_ai, stop_ai, generate_response, generate_batch_response, is_model_ready, MAX_BATCH_SIZE
from diagnostics import log_batch_metrics

# Load environment variables from .env if present
load_dotenv()

# Configurable settings via env vars
BASE_MODEL_ID = os.getenv("BASE_MODEL_ID", "meta-llama/Llama-2-7b-hf")
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "./lora-email-json-adapter")
HF_TOKEN = os.getenv("HFToken")
HF_ADAPTER_REPO = os.getenv("HF_ADAPTER_REPO")  # optional
API_KEY = os.getenv("API_KEY")  # optional simple auth
ALLOW_ORIGINS = os.getenv("ALLOW_ORIGINS", "*")  # comma-separated origins or *

# AI runtime handled by ai_service; server only wires endpoints.

# Initialize FastAPI
app = FastAPI(title="Email JSON Extraction Service", version="0.1.0")

# CORS configuration
origins = [o.strip() for o in ALLOW_ORIGINS.split(",")] if ALLOW_ORIGINS else ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response models
class GenerateRequest(BaseModel):
    email: str
    max_new_tokens: int = 128
    temperature: float = 0.0  # keep deterministic by default

class GenerateResponse(BaseModel):
    result: list | None  # parsed JSON array of objects
    raw_text: str        # raw generated text (for debugging)

class GenerateBatchRequest(BaseModel):
    emails: list[str]
    max_new_tokens: int = 128
    temperature: float = 0.0

class GenerateBatchResponse(BaseModel):
    results: list[GenerateResponse]  # one entry per input email, in the same order
    processed: int                   # number of emails that were actually sent to the model
    skipped: int                     # number of emails skipped (empty strings)

# Instruction content and generation are handled in ai_service.

# Startup/Shutdown events call into ai_service
@app.on_event("startup")
def _startup_event():
    start_ai()

@app.on_event("shutdown")
def _shutdown_event():
    stop_ai()

# Health endpoint
@app.get("/health")
def health():
    print("health called")
    return {"status": "ok"}

# Simple API key check (optional)
def require_api_key(x_api_key: str | None) -> None:
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")

# Generation endpoint
@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest, x_api_key: str | None = Header(default=None)):
    print("Generate called from webapp")
    require_api_key(x_api_key)

    if not req.email or not req.email.strip():
        raise HTTPException(status_code=400, detail="'email' must be a non-empty string")

    # Check if model is ready, if not this will trigger wake-up in generate_response
    if not is_model_ready():
        print("[server] Model is sleeping, will wake up during generation")
    
    try:
        parsed, raw_text = generate_response(
            email=req.email,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
        )
        print(parsed)
        return GenerateResponse(result=parsed, raw_text=raw_text)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=f"AI service unavailable: {str(e)}")
    except Exception as e:
        print(f"[server] Error during generation: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during text generation")

# Batch generation endpoint
@app.post("/generate_batch", response_model=GenerateBatchResponse)
def generate_batch(req: GenerateBatchRequest, x_api_key: str | None = Header(default=None)):
    print(f"Generate batch called from webapp ({len(req.emails)} emails)")
    require_api_key(x_api_key)

    if not req.emails:
        raise HTTPException(status_code=400, detail="'emails' must be a non-empty list")

    # Filter out blank entries but track originals so we can reinsert N/A placeholders
    indexed = [(i, e) for i, e in enumerate(req.emails) if e and e.strip()]
    skipped = len(req.emails) - len(indexed)

    if not indexed:
        raise HTTPException(status_code=400, detail="All emails in the batch are empty")

    if len(indexed) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"Batch size {len(indexed)} exceeds MAX_BATCH_SIZE={MAX_BATCH_SIZE}. Split into smaller chunks."
        )

    if not is_model_ready():
        print("[server] Model is sleeping, will wake up during generation")

    try:
        valid_emails = [e for _, e in indexed]
        start_t = time.time()
        batch_results = generate_batch_response(
            emails=valid_emails,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
        )
        elapsed = time.time() - start_t
        # Log metrics (non-blocking, minimal)
        try:
            log_batch_metrics(batch_size=len(valid_emails), num_emails=len(valid_emails), elapsed_s=elapsed,
                              extra={"endpoint": "/generate_batch"})
        except Exception:
            pass
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=f"AI service unavailable: {str(e)}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"[server] Error during batch generation: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during batch generation")

    # Rebuild full result list in original order, filling blanks with a neutral response
    blank_placeholder = GenerateResponse(result=None, raw_text="")
    responses: list[GenerateResponse] = [blank_placeholder] * len(req.emails)
    for (orig_idx, _), (parsed, raw_text) in zip(indexed, batch_results):
        responses[orig_idx] = GenerateResponse(result=parsed, raw_text=raw_text)

    print(batch_results)
    return GenerateBatchResponse(results=responses, processed=len(indexed), skipped=skipped)


# To run: uvicorn server:app --host 0.0.0.0 --port 8000
