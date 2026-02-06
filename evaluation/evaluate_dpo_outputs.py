# scripts/evaluate_dpo_outputs.py

"""
Evaluation for DPO outputs.

Metrics:
- BERTScore (roberta-large-mnli)
- SBERT (mpnet, roberta)
- BLEU
- ROUGE-L
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List
import nltk
import evaluate
from bert_score import score as bert_score
from sentence_transformers import SentenceTransformer, util


BERTSCORE_MODEL = "roberta-large-mnli"

SBERT_MODELS = {
    "mpnet": "all-mpnet-base-v2",
    "roberta": "roberta-large-nli-stsb-mean-tokens",
}

nltk.download("punkt", quiet=True)
bleu = evaluate.load("bleu")
rouge = evaluate.load("rouge")

sbert_models = {
    name: SentenceTransformer(model)
    for name, model in SBERT_MODELS.items()
}

def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_json(path: str, data: List[Dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def main(args):
    data = load_jsonl(args.input)

    refs = [d["reference"] for d in data]
    chosen = [d["chosen"] for d in data]
    rejected = [d["rejected"] for d in data]

    print("Computing BERTScore...")
    _, _, f1_chosen = bert_score(
        chosen, refs, model_type=BERTSCORE_MODEL, lang="en"
    )
    _, _, f1_rejected = bert_score(
        rejected, refs, model_type=BERTSCORE_MODEL, lang="en"
    )

    print("Computing SBERT / BLEU / ROUGE...")
    output = []

    for i, d in enumerate(data):
        entry = {
            "question": d["question"],
            "chosen": chosen[i],
            "rejected": rejected[i],
            "reference": refs[i],
            "bertscore_chosen": f1_chosen[i].item(),
            "bertscore_rejected": f1_rejected[i].item(),
            "bertscore_delta": f1_chosen[i].item() - f1_rejected[i].item(),
            "bleu_chosen": bleu.compute(
                predictions=[chosen[i]], references=[[refs[i]]]
            )["bleu"],
            "bleu_rejected": bleu.compute(
                predictions=[rejected[i]], references=[[refs[i]]]
            )["bleu"],
            "rougeL_chosen": rouge.compute(
                predictions=[chosen[i]], references=[refs[i]]
            )["rougeL"],
            "rougeL_rejected": rouge.compute(
                predictions=[rejected[i]], references=[refs[i]]
            )["rougeL"],
        }

        for name, model in sbert_models.items():
            c_emb = model.encode(chosen[i], convert_to_tensor=True, normalize_embeddings=True)
            r_emb = model.encode(rejected[i], convert_to_tensor=True, normalize_embeddings=True)
            ref_emb = model.encode(refs[i], convert_to_tensor=True, normalize_embeddings=True)

            entry[f"sbert_{name}_chosen"] = util.cos_sim(c_emb, ref_emb).item()
            entry[f"sbert_{name}_rejected"] = util.cos_sim(r_emb, ref_emb).item()
            entry[f"sbert_{name}_delta"] = (
                entry[f"sbert_{name}_chosen"] - entry[f"sbert_{name}_rejected"]
            )

        output.append(entry)

    save_json(args.output, output)
    print(f"Saved DPO evaluation to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="DPO output JSONL")
    parser.add_argument("--output", required=True, help="Evaluation result JSON")
    main(parser.parse_args())
