# Email JSON Extraction Microservice

This turns your local LLaMA + LoRA setup into a small HTTP API you can call from a web app running anywhere that can reach your home desktop.

## Overview
- Loads your base model (`meta-llama/Llama-2-7b-hf`) plus the LoRA adapter from `lora-email-json-adapter` (or from `HF_ADAPTER_REPO`).
- Exposes `POST /generate` to accept an email body and return the extracted JSON array.
- Includes optional API key and CORS configuration.

## Prerequisites
- Python 3.10+ recommended.
- A working environment that can already run `run_inference.py` (i.e., `transformers`, `peft`, `torch`, `accelerate`, and optionally `bitsandbytes` with CUDA).
- Hugging Face token (`HFToken`) with access to Llama 2.

> Windows note: `bitsandbytes` 4-bit quantization often targets Linux + CUDA. If your current `run_inference.py` works, reuse that environment. If not, remove quantization config and run in float16 or on CPU (much slower).

## Quick Start

1. Create a `.env` file in the workspace (same folder as `server.py`) with:

```
HFToken=hf_...your_token...
# HF_ADAPTER_REPO=your-username/adapter-repo   # optional, if loading from Hub
# BASE_MODEL_ID=meta-llama/Llama-2-7b-hf       # optional override
# ADAPTER_PATH=./lora-email-json-adapter      # optional override
# API_KEY=change_me                           # optional, enables header auth
# ALLOW_ORIGINS=http://localhost:3000,*       # optional, CORS list
```

2. Install API dependencies (reuse your existing ML libs):

```
pip install -r requirements-api.txt
```

3. Run the server:

```
uvicorn server:app --host 0.0.0.0 --port 8000
```

- On Windows Firewall prompt, allow access so your web app can reach it.
- If you want to run it only locally, use `--host 127.0.0.1`.

## API

### Health
- `GET /health` → `{ "status": "ok" }`

### Generate
- `POST /generate`
- Headers: `X-API-Key: <API_KEY>` (only if `API_KEY` is set in `.env`)
- Body:
```
{
  "email": "...raw email text...",
  "max_new_tokens": 128,
  "temperature": 0.0
}
```
- Response:
```
{
  "result": [
    {"job": "...", "company": "...", "status": "..."}
  ],
  "raw_text": "[ ... ]"
}
```
> If the model emits extra text or invalid JSON, `result` will be `null` and you can inspect `raw_text`.

## Curl Test

```
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -H "X-API-Key: change_me" \
  -d "{\"email\": \"Thank you for completing the CodeSignal assessment...\"}"
```

## Web App Integration (Example)

Minimal fetch example from a frontend:

```js
async function extract(emailText) {
  const resp = await fetch("http://YOUR-HOME-IP:8000/generate", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-API-Key": "change_me", // only if you set API_KEY
    },
    body: JSON.stringify({ email: emailText, max_new_tokens: 128, temperature: 0.0 }),
  });
  if (!resp.ok) throw new Error("API error: " + resp.status);
  return resp.json();
}
```

## Running on Home Desktop
- Use `0.0.0.0` and ensure your firewall allows inbound on port 8000.
- For access from outside your LAN, prefer a secure tunnel (e.g., Cloudflare Tunnel, Tailscale) over port-forwarding.
- If you port-forward, set `API_KEY`, restrict origins with `ALLOW_ORIGINS`, and consider TLS termination (e.g., via a reverse proxy like Nginx).

## Troubleshooting
- CUDA/GPU: Ensure `torch.cuda.is_available()` returns true if you rely on 4-bit. If not, remove `BitsAndBytesConfig` and run on CPU.
- HF access: Verify `HFToken` is valid and that you accepted the Llama 2 license.
- Adapter: Confirm `lora-email-json-adapter/` exists or set `HF_ADAPTER_REPO`.
- JSON parsing: If `result` is null, inspect `raw_text` and consider adjusting the instruction or adding output post-processing.
