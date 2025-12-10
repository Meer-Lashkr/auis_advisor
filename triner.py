# gpt2_advisor_train.py
# Fine-tune GPT-2 (small) on AUIS advisor data with LoRA

# =========================
# 1. Install dependencies
# =========================
# !pip install -q "transformers>=4.38" "peft>=0.10" "accelerate>=0.27" datasets

import os
import json
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model

print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")

# =========================
# 2. Load training data
# =========================
training_file_path = "training_data.jsonl"  # upload this file in Colab Files

if not os.path.exists(training_file_path):
    raise FileNotFoundError(
        f"{training_file_path} not found. Upload training_data.jsonl to /content first."
    )

def load_jsonl_data(file_path):
    """Load JSONL training data and format for fine-tuning."""
    data = []
    with open(file_path, "r") as f:
        for line in f:
            if line.strip():
                ex = json.loads(line)
                if ex.get("input"):
                    text = (
                        f"Instruction: {ex['instruction']}\n"
                        f"Input: {ex['input']}\n"
                        f"Output: {ex['output']}"
                    )
                else:
                    text = f"Instruction: {ex['instruction']}\nOutput: {ex['output']}"
                data.append({"text": text})
    return data

print("Loading training data...")
raw_data = load_jsonl_data(training_file_path)
print(f"✅ Loaded {len(raw_data)} examples")
print("\nSample:\n", raw_data[0]["text"][:300], "...")

dataset = Dataset.from_dict({"text": [d["text"] for d in raw_data]})
split = dataset.train_test_split(test_size=0.2, seed=42)
train_dataset = split["train"]
eval_dataset = split["test"]
print(f"\nTrain: {len(train_dataset)}  |  Eval: {len(eval_dataset)}")

# =========================
# 3. Load GPT-2 base model
# =========================
model_name = "gpt2"  # small, 124M params

print("\nLoading GPT-2 base model...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
)
print("✅ GPT-2 loaded")

# =========================
# 4. Apply LoRA
# =========================
print("\nSetting up LoRA...")

# typical GPT-2 attention/MLP target modules
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["c_attn", "c_proj", "c_fc"],  # GPT-2 module names
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(
    f"Trainable params: {trainable_params:,} "
    f"({100 * trainable_params / total_params:.2f}%)"
)

# =========================
# 5. Tokenizer & preprocessing
# =========================
print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def preprocess_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=512,
        padding="max_length",
    )

print("Tokenizing datasets...")
tokenized_train = train_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=["text"],
)
tokenized_eval = eval_dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=["text"],
)
print("✅ Tokenization complete")

# =========================
# 6. TrainingArguments
# =========================
print("\nSetting up TrainingArguments...")
output_dir = "./gpt2_advisor_model"

training_args = TrainingArguments(
    output_dir=output_dir,
    overwrite_output_dir=True,
    num_train_epochs=5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=4,
    learning_rate=5e-5,
    lr_scheduler_type="linear",
    warmup_ratio=0.1,
    logging_steps=20,
    eval_steps=100,
    save_steps=100,
    save_total_limit=2,
    max_grad_norm=1.0,
    seed=42,
    report_to=["none"],
)

print(
    f"Epochs: {training_args.num_train_epochs}, "
    f"Batch size: {training_args.per_device_train_batch_size}, "
    f"LR: {training_args.learning_rate}"
)

# =========================
# 7. Trainer
# =========================
print("\nInitializing Trainer...")
data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

trainer = Trainer(
    model=model,
    tokenizer=tokenizer,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    data_collator=data_collator,
)
print("✅ Trainer ready")

# =========================
# 8. Train & evaluate
# =========================
print("\nStarting fine-tuning...")
train_result = trainer.train()
print("\n======== TRAINING COMPLETE ========")
print(f"Training loss: {train_result.training_loss:.4f}")

print("\nEvaluating on validation set...")
eval_results = trainer.evaluate()
print(f"Eval loss: {eval_results['eval_loss']:.4f}")

# =========================
# 9. Save adapter
# =========================
adapter_dir = "./academic_advisor_adapter_gpt2"
print(f"\nSaving LoRA adapter to {adapter_dir} ...")
model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)
print("✅ Adapter + tokenizer saved")

# =========================
# 10. Quick sanity test
# =========================
print("\n======== QUICK TEST ========")

test_device = next(model.parameters()).device  # GPU or CPU

def generate_response(instruction, input_text=""):
    if input_text:
        prompt = f"Instruction: {instruction}\nInput: {input_text}\nOutput:"
    else:
        prompt = f"Instruction: {instruction}\nOutput:"

    inputs = tokenizer(prompt, return_tensors="pt").to(test_device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "Output:" in text:
        text = text.split("Output:")[-1].strip()
    return text

test_cases = [
    ("Tell me about SE 301", ""),
    ("What should I take next semester?", "Credits completed: 87, Current semester: Fall 2025"),
]

for instr, inp in test_cases:
    print(f"\nInstruction: {instr}")
    if inp:
        print(f"Input: {inp}")
    resp = generate_response(instr, inp)
    print("Response:", resp[:300], "...")

print("\n======== DONE ========")
print("Adapter saved in ./academic_advisor_adapter_gpt2 (base model = gpt2).")
