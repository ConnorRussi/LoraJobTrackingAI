import os
import json
import torch
import threading
import time
import gc
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()

# Configurable settings via env vars
BASE_MODEL_ID = os.getenv("BASE_MODEL_ID", "meta-llama/Llama-2-7b-hf")
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "./lora-email-json-adapter")
HF_TOKEN = os.getenv("HFToken")
HF_ADAPTER_REPO = os.getenv("HF_ADAPTER_REPO")  # optional
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "16"))  # cap per request to avoid VRAM OOM

# Globals for model state

# Model state and inactivity timer
_model = None
_tokenizer = None
_use_cuda = torch.cuda.is_available()
_bnb_config = None

# Inactivity/sleep logic
_last_activity = 0.0
_sleep_timeout = int(os.getenv("AI_SLEEP_TIMEOUT", "120"))  # seconds, default 2 min (120)
_lock = threading.Lock()
_sleeper_thread = None
_stop_sleeper = False

if _use_cuda:
    _bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

# Instruction must match training for best results
STANDARD_INSTRUCTION = (
    "Return ONLY a single JSON array of objects, each in this format: "
    "{\"job\": \"...\", \"company\": \"...\", \"status\": \"...\"}. "
    "Do NOT include markdown, code blocks, or any extra text. "
    "Statuses: applied, Technical assessment, interviewing, offered, rejected, other, UnSure. "
    "LOGIC: "
    "0. if the email does not seem to be about a job application return n/a for all sections of output json"
    "1. For 'job': Extract the specific title (e.g., 'Software Engineer'). If no title is found, use '[Company Name] Role'. "
    "   Never use generic terms like 'Application'. Include location/ID in 'job' if available. "
    "2. If a coding platform (CodeSignal, HackerRank, etc.) or 'coding challenge' is named, use 'Technical assessment'. "
    "3. If 'Round [Number]', 'Live', or 'Video/Digital Interview' is mentioned without a coding platform, use 'interviewing'. "
    "4. If text says 'move forward with other candidates' or 'not moving forward', use 'rejected'. "
    "5. If offer language is present (e.g., 'offer', 'salary', 'start date'), use 'offered'. "
    "If multiple positions are mentioned, output one object per position."
)
def start_ai() -> None:
    """Initialize and load the model + tokenizer + adapter into memory. Resets inactivity timer."""
    global _model, _tokenizer, _last_activity, _sleeper_thread, _stop_sleeper
    with _lock:
        if _model is not None and _tokenizer is not None:
            _last_activity = time.time()
            return  # already started

        print("[ai_service] Setting up model configuration...")
        print(f"[ai_service] CUDA available: {_use_cuda}")

        # Clear any existing GPU memory before loading
        _clear_gpu_memory()
        
        print(f"[ai_service] Loading base model: {BASE_MODEL_ID}...")
        device_map = None
        if _use_cuda:
            # Use more conservative device mapping to avoid memory issues
            device_map = "auto"
            
        _model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            quantization_config=_bnb_config,
            device_map=device_map,
            token=HF_TOKEN,
            torch_dtype=torch.bfloat16 if _use_cuda else torch.float32,
            low_cpu_mem_usage=True,
        )

        print("[ai_service] Loading tokenizer...")
        _tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, token=HF_TOKEN)
        if _tokenizer.pad_token is None:
            _tokenizer.pad_token = _tokenizer.eos_token

        print("[ai_service] Loading LoRA adapter...")
        if HF_ADAPTER_REPO:
            _model = PeftModel.from_pretrained(_model, HF_ADAPTER_REPO, token=HF_TOKEN)
        else:
            _model = PeftModel.from_pretrained(_model, ADAPTER_PATH)

        _last_activity = time.time()
        # Start sleeper thread if not running
        if _sleeper_thread is None or not _sleeper_thread.is_alive():
            _stop_sleeper = False
            _sleeper_thread = threading.Thread(target=_sleeper_loop, daemon=True)
            _sleeper_thread.start()

def is_model_ready() -> bool:
    """Check if the model is currently loaded and ready for inference."""
    global _model, _tokenizer
    with _lock:
        return _model is not None and _tokenizer is not None

def _clear_gpu_memory():
    """Aggressively clear GPU memory."""
    if _use_cuda:
        try:
            # Force garbage collection
            gc.collect()
            # Clear CUDA cache multiple times
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.empty_cache()
            print("[ai_service] GPU memory cleared")
        except Exception as e:
            print(f"[ai_service] Error clearing GPU memory: {e}")

def stop_ai() -> None:
    """Unload model from memory and free CUDA cache if applicable."""
    global _model, _tokenizer, _stop_sleeper
    with _lock:
        if _model is not None:
            # Properly delete model and tokenizer
            print("[ai_service] Unloading model...")
            del _model
            del _tokenizer
            _model = None
            _tokenizer = None
            
        _stop_sleeper = True
        
    # Clear GPU memory outside the lock
    _clear_gpu_memory()
    print("[ai_service] Model stopped and resources released.")

def _sleeper_loop():
    global _model, _tokenizer, _last_activity, _stop_sleeper
    while not _stop_sleeper:
        time.sleep(5)
        should_sleep = False
        with _lock:
            if _model is not None and (time.time() - _last_activity > _sleep_timeout):
                print(f"[ai_service] Inactive for {_sleep_timeout} seconds, unloading model.")
                # Mark for cleanup but don't do it inside the lock
                del _model
                del _tokenizer
                _model = None
                _tokenizer = None
                should_sleep = True
                
        # Clear GPU memory outside the lock to avoid deadlock
        if should_sleep:
            _clear_gpu_memory()

def generate_response(email: str, max_new_tokens: int = 128, temperature: float = 0.0) -> tuple[list | None, str]:
    """
    Generate a JSON array based on the provided email content.
    Returns (parsed_list_or_None, raw_text_string).
    """
    global _last_activity
    
    # Check if model needs to be started and wait for it to be ready
    with _lock:
        if _model is None or _tokenizer is None:
            print("[ai_service] Model not ready, starting AI...")
            # Release lock temporarily to allow start_ai to complete
            pass
    
    # Start AI outside the lock to prevent deadlock
    if not is_model_ready():
        start_ai()
        
        # Wait for model to be ready (with timeout)
        wait_start = time.time()
        while not is_model_ready() and (time.time() - wait_start < 120):  # 2 min timeout (120)
            time.sleep(1)
            print("[ai_service] Waiting for model to load...")
        
        if not is_model_ready():
            raise RuntimeError("Failed to load AI model within timeout")
    
    # Update activity timer and get references to model
    with _lock:
        _last_activity = time.time()
        model = _model
        tokenizer = _tokenizer
        use_cuda = _use_cuda

    prompt = f"### Instruction:\n{STANDARD_INSTRUCTION}\n\n### Input:\n{email}\n\n### Response:\n"

    inputs = tokenizer(prompt, return_tensors="pt")
    if use_cuda:
        inputs = inputs.to("cuda")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=temperature > 0.0,
            temperature=temperature,
        )

    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)

    marker = "### Response:\n"
    start = full_output.find(marker)
    if start != -1:
        raw_text = full_output[start + len(marker):].strip()
    else:
        raw_text = full_output.strip()

    parsed: list | None = None
    try:
        parsed_json = json.loads(raw_text)
        if isinstance(parsed_json, list):
            parsed = parsed_json
    except Exception:
        parsed = None

    return parsed, raw_text


def generate_batch_response(emails: list[str], max_new_tokens: int = 128, temperature: float = 0.0) -> list[tuple[list | None, str]]:
    """
    Generate JSON arrays for a list of emails in a single batched GPU call.
    Returns a list of (parsed_list_or_None, raw_text_string) tuples in the same order as input.
    Caps at MAX_BATCH_SIZE per call to protect VRAM.
    """
    global _last_activity

    if not emails:
        return []

    if len(emails) > MAX_BATCH_SIZE:
        raise ValueError(f"Batch size {len(emails)} exceeds MAX_BATCH_SIZE={MAX_BATCH_SIZE}. Split into smaller chunks.")

    # Wake model if needed
    if not is_model_ready():
        start_ai()
        wait_start = time.time()
        while not is_model_ready() and (time.time() - wait_start < 120):
            time.sleep(1)
            print("[ai_service] Waiting for model to load...")
        if not is_model_ready():
            raise RuntimeError("Failed to load AI model within timeout")

    with _lock:
        _last_activity = time.time()
        model = _model
        tokenizer = _tokenizer
        use_cuda = _use_cuda

    prompts = [
        f"### Instruction:\n{STANDARD_INSTRUCTION}\n\n### Input:\n{email}\n\n### Response:\n"
        for email in emails
    ]

    # Decoder-only models (Llama) require LEFT padding so all sequences end at the same
    # position and generation starts correctly for every item in the batch.
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1024,
    )

    tokenizer.padding_side = original_padding_side  # restore

    if use_cuda:
        inputs = inputs.to("cuda")

    gen_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=temperature > 0.0,
    )
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature

    with torch.no_grad():
        batch_output_ids = model.generate(**gen_kwargs)

    marker = "### Response:\n"
    results: list[tuple[list | None, str]] = []

    for output_ids in batch_output_ids:
        full_output = tokenizer.decode(output_ids, skip_special_tokens=True)
        start = full_output.find(marker)
        raw_text = full_output[start + len(marker):].strip() if start != -1 else full_output.strip()

        parsed: list | None = None
        try:
            parsed_json = json.loads(raw_text)
            if isinstance(parsed_json, list):
                parsed = parsed_json
        except Exception:
            parsed = None

        results.append((parsed, raw_text))

    return results
