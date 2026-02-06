# router.py

import time
import logging
import torch

from app.rag_engine import answer_with_rag
from app.sft_engine import answer_with_sft
from app.utils import select_pipeline

logger = logging.getLogger("qa_router")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)


def route_query(question: str, mode: str = "auto") -> dict:
    logger.info("=" * 60)
    logger.info(f"Question: {question}")
    logger.info(f"Mode: {mode}")

    if torch.cuda.is_available():
        logger.info(f"Device: CUDA ({torch.cuda.get_device_name(0)})")
    else:
        logger.info("Device: CPU")

    start = time.time()

    try:
        if mode == "auto":
            mode = select_pipeline(question)
            logger.info(f"Heuristic selected pipeline: {mode}")

        if mode == "rag":
            answer = answer_with_rag(question)
        elif mode == "sft":
            answer = answer_with_sft(question)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        logger.info(f"Inference time: {time.time() - start:.2f}s")
        logger.info("=" * 60)
        return {"answer": answer}

    except Exception as e:
        logger.exception("Inference failed")
        return {"error": str(e)}
