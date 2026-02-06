# app/sft_engine.py

"""
Provides a unified inference interface for
Supervised Fine-Tuned (LoRA).
"""

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from peft import PeftModel
import torch
from typing import Dict, Optional


# Wrap LoRA fine-tuned model
class SFTInferenceEngine:

    def __init__(
        self,
        base_model_path: str,
        lora_model_path: str,
        max_new_tokens: int = 512,
    ):
        self.base_model_path = base_model_path
        self.lora_model_path = lora_model_path
        self.max_new_tokens = max_new_tokens

        self._pipe = None  # lazy loaded

    # Load tokenizer, base model, and apply LoRA weights
    def _load_model(self):
   
        device = "cuda" if torch.cuda.is_available() else "cpu"

        tokenizer = AutoTokenizer.from_pretrained(self.base_model_path)

        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_path,
            device_map="auto",
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        )

        model = PeftModel.from_pretrained(base_model, self.lora_model_path)

        self._pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=self.max_new_tokens,
        )

    # Generate answer using the fine-tuned model
    def answer(self, question: str) -> Dict:

        if self._pipe is None:
            self._load_model()

        prompt = f"<s>[INST] {question} [/INST]"
        raw_output = self._pipe(prompt)[0]["generated_text"]

        answer = raw_output.replace(prompt, "").strip()

        return {
            "answer": answer,
            "engine": "sft",
        }

_sft_engine: Optional[SFTInferenceEngine] = None

#  SFT inference entry point by router or API layer
def answer_with_sft(question: str) -> Dict:

    global _sft_engine
    if _sft_engine is None:
        _sft_engine = SFTInferenceEngine(
            base_model_path="models/Mistral-7B-Instruct-v0.1",
            lora_model_path="outputs/lora-mistral-v3",
        )

    return _sft_engine.answer(question)
