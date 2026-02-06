# Simulated Enterprise LLM for Internal Retrieval with RAG, SFT, and RLHF

This repository presents a LLM system that integrates retrieval-augmented generation (RAG), supervised fine-tuning (LoRA / QLoRA), preference optimization (DPO), automated evaluation, and online serving. The project demonstrates end-to-end system thinking for enterprise LLM applications.

## System Overview

### Architecture

![LLM pipeline](architecture/LLM_pipeline.png)

![LLM pipeline simplified](architecture/LLM_pipeline_simplified.png)

The project covers a complete LLM pipeline, including:

- Data preparation and preprocessing
- Knowledge indexing with FAISS for RAG
- Model training with LoRA / DPO
- Answer generation and evaluation
- Iterative model improvement
- Online inference with heuristic routing

## Key Design Principles

- **Pipeline Coverage:** From raw documents to trained models and online inference.
- **Clear Separation of Responsibilities:** Data preparation, training, evaluation, and serving are isolated into distinct modules.
- **Explicit Role Distinction:** RAG for knowledge grounding; SFT / DPO for capability and preference learning.
- **Automation as an Extensible Concept:** Automated fine-tuning and routing are designed as scalable pipelines.

## Repository Structure

- pipelines/        # Data processing and orchestration pipelines
- training/         # LoRA and DPO training scripts
- scripts/          # Data preparation utilities
- evaluation/       # Automated evaluation metrics
- generate_ans/     # Answer generation for comparison
- serving/          # Inference engine, routing logic, and demo UI

## Data Preparation & Knowledge Indexing

Domain knowledge is simulated using approximately 50 research papers related to adversarial machine learning. Processing steps:

1. PDF parsing and cleaning
2. Text chunking
3. Sentence-Transformer embeddings
4. FAISS (FlatL2) index construction

Relevant modules:

- `scripts/data_preparation/pdf_loader.py`
- `scripts/data_preparation/chunk_text.py`
- `pipelines/main_prepare_chunks.py`
- `pipelines/build_faiss.py`

## Supervised Fine-Tuning (SFT)

### Training Data

- Manually designed questions
- LLM-generated QA pairs
- Converted into chat-style SFT format

### Training Setup

- Base model: Mistral-7B
- Method: LoRA / QLoRA
- Iterative versions: v1 → v3

Relevant module:

- `training/train_lora.py`

## Evaluation & Failure Case Analysis

Answers are generated using both RAG and SFT pipelines. Automated evaluation metrics include:

- BLEU
- ROUGE-L
- BERTScore
- Sentence-BERT similarity

Relevant modules:

- `generate_ans/generate_rag_vs_sft_answers.py`
- `evaluation/evaluate_generated_answers.py`

## Iterative Improvement Loop

Evaluation-driven iteration strategy:

1. Identify cases where SFT underperforms RAG
2. Apply:
   - Answer rewriting
   - Question paraphrasing
   - Data replay
3. Remove low-quality samples to prevent error amplification

This loop is repeated across multiple training iterations (v1–v3).

## Preference Optimization with DPO

Direct Preference Optimization (DPO) is applied on top of the LoRA v3 model. Outputs from RAG, SFT, and DPO are compared under the same evaluation framework.

Relevant modules:

- `training/train_dpo.py`
- `evaluation/evaluate_dpo_outputs.py`

## Automation & Heuristic Control

- Automated pipeline monitors data growth and triggers fine-tuning when thresholds are met.
- Inference routing supports:
  - Manual mode selection (RAG / SFT)
  - Heuristic-based routing in Auto mode

Relevant modules:

- `pipelines/automated_pipeline.py`
- `serving/app/automated_trigger.py`
- `serving/app/router.py`

## Serving & Demo

- Modular inference engines for RAG and SFT
- FastAPI-based backend
- Streamlit demo interface
- Dockerized deployment for reproducibility

Relevant modules:

- `serving/app/main.py`
- `serving/streamlit_app.py`
- `serving/Dockerfile`

## Scope of this Repository

### Focus

- System architecture and pipeline design
- Training, evaluation, and iteration workflows
- Enterprise-oriented LLM integration patterns

### Excluded

- Raw datasets and proprietary documents
- QA generation prompts
- Subjective or manually curated data content



