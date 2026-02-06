# scripts/evaluate_generated_answers.py
"""
Evaluation for Generated Answers (RAG vs SFT)

Metrics:
- BERTScore (deberta, roberta)
- SBERT (mpnet, roberta)
- BLEU
- ROUGE-L
- COMET 
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List
import nltk
import evaluate
import torch
from sentence_transformers import SentenceTransformer, util
from bert_score import score as bert_score


nltk.download("punkt", quiet=True)
bleu = evaluate.load("bleu")
rouge = evaluate.load("rouge")


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_json(path: str, data: List[Dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main(args):
    results = load_jsonl(args.input)
    groundtruth = {
        item["question"]: item["reference"]
        for item in load_jsonl(args.groundtruth)
    }

    sft_preds = [r["sft_answer"] for r in results]
    rag_preds = [r["rag_answer"] for r in results]
    refs = [groundtruth.get(r["question"], "") for r in results]

    # ---- BERTScore ----
    print(" Computing BERTScore (RoBERTa & DeBERTa)...")

    bertscore_models = {
        "roberta": "roberta-large-mnli",
        "deberta": "microsoft/deberta-xlarge-mnli",
    }

    bertscore_results = {}

    for name, model_name in bertscore_models.items():
        print(f"  - BERTScore using {model_name}")
        P_sft, R_sft, F1_sft = bert_score(
            sft_preds,
            refs,
            model_type=model_name,
            lang="en",
            verbose=False,
        )
        P_rag, R_rag, F1_rag = bert_score(
            rag_preds,
            refs,
            model_type=model_name,
            lang="en",
            verbose=False,
        )

        bertscore_results[name] = {
            "sft_f1": [f.item() for f in F1_sft],
            "rag_f1": [f.item() for f in F1_rag],
        }

    # ---- SBERT ----
    print(" Computing SBERT cosine similarity...")
    sbert_models = {
        "mpnet": SentenceTransformer("all-mpnet-base-v2"),
        "roberta": SentenceTransformer("roberta-large-nli-stsb-mean-tokens")
    }

    sbert_scores = {k: [] for k in sbert_models}

    for r, ref in zip(results, refs):
        for name, model in sbert_models.items():
            ref_emb = model.encode(ref, convert_to_tensor=True, normalize_embeddings=True)
            sft_emb = model.encode(r["sft_answer"], convert_to_tensor=True, normalize_embeddings=True)
            rag_emb = model.encode(r["rag_answer"], convert_to_tensor=True, normalize_embeddings=True)

            sbert_scores[name].append({
                "sft": util.cos_sim(sft_emb, ref_emb).item(),
                "rag": util.cos_sim(rag_emb, ref_emb).item()
            })

    # ---- BLEU & ROUGE ----
    print(" Computing BLEU & ROUGE-L...")
    bleu_scores, rouge_scores = [], []

    for r, ref in zip(results, refs):
        bleu_scores.append({
            "sft": bleu.compute(predictions=[r["sft_answer"]], references=[[ref]])["bleu"],
            "rag": bleu.compute(predictions=[r["rag_answer"]], references=[[ref]])["bleu"]
        })
        rouge_scores.append({
            "sft": rouge.compute(predictions=[r["sft_answer"]], references=[ref])["rougeL"],
            "rag": rouge.compute(predictions=[r["rag_answer"]], references=[ref])["rougeL"]
        })

    # ---- Assemble Output ----
    final_output = []
    for i, r in enumerate(results):
        entry = {
            "question": r["question"],
            "reference": refs[i],
            "sft_answer": r["sft_answer"],
            "rag_answer": r["rag_answer"],
            "bleu_sft": bleu_scores[i]["sft"],
            "bleu_rag": bleu_scores[i]["rag"],
            "rougeL_sft": rouge_scores[i]["sft"],
            "rougeL_rag": rouge_scores[i]["rag"],
        }
        # BERTScore 
        for name in bertscore_models:
            entry[f"bertscore_{name}_sft_f1"] = bertscore_results[name]["sft_f1"][i]
            entry[f"bertscore_{name}_rag_f1"] = bertscore_results[name]["rag_f1"][i]
        # SBERT
        for name in sbert_models:
            entry[f"sbert_{name}_sft"] = sbert_scores[name][i]["sft"]
            entry[f"sbert_{name}_rag"] = sbert_scores[name][i]["rag"]

        final_output.append(entry)

    save_json(args.output, final_output)
    print(f" Evaluation completed. Saved to: {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Generated answers JSONL")
    parser.add_argument("--groundtruth", required=True, help="Ground truth JSONL")
    parser.add_argument("--output", required=True, help="Output evaluation JSON")
    parser.add_argument("--bertscore_model", default="roberta-large-mnli")

    main(parser.parse_args())
