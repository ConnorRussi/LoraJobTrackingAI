import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

#loading data for training
from datasets import load_dataset #converts jsonl to format PyTorch can understand
from transformers import TrainingArguments #config class
from trl import SFTTrainer, SFTConfig # Import SFTConfig to fix max_seq_length error

from huggingface_hub import login
import os
from dotenv import load_dotenv
# Load environment variables from .env file
load_dotenv()

# --- DIAGNOSTICS START ---
print("=== SYSTEM DIAGNOSTICS ===")
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA Device Count: {torch.cuda.device_count()}")
    print(f"Current Device: {torch.cuda.current_device()}")
    print(f"Device Name: {torch.cuda.get_device_name(0)}")
else:
    print("WARNING: No CUDA device detected. 4-bit quantization requires a GPU.")
print("==========================")
# --- DIAGNOSTICS END ---

# Get the token from environment variables
hf_token = os.getenv("HFToken")

# Authenticate with Hugging Face
print("Step 1: Authenticating with HuggingFace...")
login(token=hf_token)

#hardware abstraction: define how we compress the model weights
#reduces the strain on hardware, allows for me on a smaller machine to run the ai
print("Step 2: Setting up quantization config...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit = True,
    bnb_4bit_quant_type = "nf4",
    bnb_4bit_compute_dtype = torch.bfloat16, # Use BF16 for computation on Ampere
    bnb_4bit_use_double_quant = True
)

# Switch to smaller Llama model for faster training
model_id = "meta-llama/Llama-2-7b-hf"

#load base model with our config we just set up
print("Step 3: Loading model (this may take 2-3 minutes)...")
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map = "auto",
    torch_dtype=torch.bfloat16, # Ensure model loads in BF16
    token=hf_token  # Llama requires authentication
)

print("Step 4: Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
tokenizer.pad_token = tokenizer.eos_token

#prepare the model for low-precision training
print("Step 5: Preparing model for training...")
model = prepare_model_for_kbit_training(model)

#define the LoRA hyperparameters
print("Step 6: Configuring LoRA...")
lora_config = LoraConfig(
    r = 16, # rank: increased to 16 for better learning capacity
    lora_alpha = 32, # alpha: increased to 32 to make updates stronger
    target_modules=["q_proj", "v_proj"], # We target the Attention layers (Query and Value).
    #4 attention layers
        #Query, what am I looking for, learns to identify important toekens
        #Key what information do I have
        #value hwat should the output be, lenrs to encode tokens into JSON structure
        #output final projection
    lora_dropout = 0.05,
    bias = "none",
    task_type = "CAUSAL_LM"
)

#Apply the LoRA layers to the model
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Standard instruction used in all prompts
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

#this is what is used in the interface after training,
def generate_prompt(email_body, json_output=None):
    prompt = f"### Instruction:\n{STANDARD_INSTRUCTION}\n\n### Input:\n{email_body}\n\n### Response:\n"
    if json_output:
        prompt += f"{json_output}"
    return prompt

#load dataset
#tells hugging faces to read a JSONL file, points to file, then tell it we are using the data for training (could also be validation)
print("Step 7: Loading dataset...")
dataset = load_dataset("json", data_files = "data.jsonl", split="train")
print(f"Dataset loaded! Size: {len(dataset)} examples")
#creates dataset object where each row is one email example

#used during training not in interface after
def formatting_func(example):
    prompt = f"### Instruction:\n{STANDARD_INSTRUCTION}\n\n### Input:\n{example['input']}\n\n### Response:\n{example['output']}"
    return prompt

#config training hyperparameters
print("Step 8: Setting up training arguments...")
training_args = SFTConfig(
    output_dir = "./lora-email-json",
    overwrite_output_dir = True, # Overwrite previous training runs
    num_train_epochs = 15, # Increased from 2 to 15 (23 examples is small, needs more passes)
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 4, # Increased to 4 for 8GB VRAM stability
    learning_rate = 1e-4,
    logging_steps = 2,
    save_steps = 5,
    fp16 = False, # Disable FP16
    bf16 = True, # Use BF16 (Native to Ampere/RTX 3060)
    optim = "paged_adamw_8bit",
    max_grad_norm = 0.3,
    gradient_checkpointing = True, # Mandatory for 7B models on 8GB VRAM
    gradient_checkpointing_kwargs = {"use_reentrant": False}, # Fixes some hanging issues
    max_length = 512, # Replaces max_seq_length
    packing = False, # Moved from SFTTrainer to SFTConfig
    dataloader_num_workers = 0, # Essential for Windows to prevent hangs
    dataloader_pin_memory = False, # Fix for "no accelerator found" warning hang
    report_to = [],
)

#create trainer
print("Step 9: Creating trainer...")
trainer = SFTTrainer(
    model = model,
    train_dataset = dataset,
    args = training_args,
    formatting_func = formatting_func
)

print("Step 10: Starting training...")
try:
    trainer.train()
    print("Saving LoRA adapter...")
    model.save_pretrained("./lora-email-json-adapter")
    tokenizer.save_pretrained("./lora-email-json-adapter")
    print("Training complete! Adapter saved to ./lora-email-json-adapter")
except Exception as e:
    print(f"Training failed: {e}")
    import traceback
    traceback.print_exc()
