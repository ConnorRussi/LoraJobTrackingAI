import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()
hf_token = os.getenv("HFToken")
hf_adapter_repo = os.getenv("HF_ADAPTER_REPO")

# 1. Setup paths
base_model_id = "meta-llama/Llama-2-7b-hf"
adapter_path = "./lora-email-json-adapter"

# 2. Quantization config (Keep consistent with training)
print("Setting up model configuration...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

# 3. Load Base Model
print(f"Loading base model: {base_model_id}...")
model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    quantization_config=bnb_config,
    device_map="auto",
    token=hf_token
)

# 4. Load Tokenizer
tokenizer = AutoTokenizer.from_pretrained(base_model_id, token=hf_token)
tokenizer.pad_token = tokenizer.eos_token

# 5. Load LoRA Adapter
if hf_adapter_repo:
    print(f"Loading LoRA adapter from Hugging Face Hub: {hf_adapter_repo}...")
    model = PeftModel.from_pretrained(model, hf_adapter_repo, token=hf_token)
else:
    print(f"Loading LoRA adapter from local path: {adapter_path}...")
    model = PeftModel.from_pretrained(model, adapter_path)

# 6. Define the Instruction (Must match training exactly for best results)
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

import json
from tqdm import tqdm

# Load test cases
test_file = "test.jsonl"
log_file = "inference_failures.log"

with open(test_file, "r", encoding="utf-8") as f:
    test_cases = [json.loads(line) for line in f if line.strip()]

failures = []

for idx, case in enumerate(tqdm(test_cases, desc="Inference Progress")):
    email_input = case["input"]
    expected_output = case["output"].strip()
    prompt = f"### Instruction:\n{STANDARD_INSTRUCTION}\n\n### Input:\n{email_input}\n\n### Response:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False,
            temperature=0.0
        )
    full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response_start = full_output.find("### Response:\n") + len("### Response:\n")
    final_json = full_output[response_start:].strip()

    # Compare outputs (exact match)
    if final_json != expected_output:
        failures.append({
            "index": idx,
            "input": email_input,
            "expected": expected_output,
            "actual": final_json
        })

# Write failures to log file
if failures:
    with open(log_file, "w", encoding="utf-8") as logf:
        for fail in failures:
            logf.write(json.dumps(fail, ensure_ascii=False) + "\n")
    print(f"\n{len(failures)} failures logged to {log_file}")
else:
    print("\nAll test cases passed!")
