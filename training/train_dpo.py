# scripts/train_dpo.py

"""
Train LoRA-based model with Direct Preference Optimization (DPO).
"""

import json
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import PeftModel, prepare_model_for_kbit_training
from trl import DPOTrainer, DPOConfig


BASE_MODEL = "models/Mistral-7B-Instruct-v0.1"
SFT_LORA_MODEL = "outputs/lora-mistral"
DPO_DATA_PATH = "data/v3/dpo_train.jsonl"
OUTPUT_DIR = "outputs/dpo-lora-mistral"


tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token


bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)


# Policy Model (LoRA)
policy_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
)

policy_model = PeftModel.from_pretrained(policy_model, SFT_LORA_MODEL)
policy_model = prepare_model_for_kbit_training(policy_model)


# Reference Model (Frozen)
ref_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
)

ref_model.eval()
for p in ref_model.parameters():
    p.requires_grad = False


def load_dpo_dataset(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return Dataset.from_list([json.loads(line) for line in f])

dataset = load_dpo_dataset(DPO_DATA_PATH)


# DPO Training
dpo_args = DPOConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=10,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=1e-5,
    logging_steps=20,
    save_steps=200,
    save_total_limit=2,
    bf16=True,
    beta=0.05,
    max_prompt_length=2000,
    max_length=2000,
    padding_value=tokenizer.pad_token_id,
    remove_unused_columns=False,
    report_to="none",
)

trainer = DPOTrainer(
    model=policy_model,
    ref_model=ref_model,
    args=dpo_args,
    train_dataset=dataset,
)

trainer.train()

policy_model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"DPO training completed. Saved to {OUTPUT_DIR}")
