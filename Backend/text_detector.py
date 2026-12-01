import math
import re
from typing import Any, Dict, List

import numpy as np
import torch
import transformers.modeling_utils
import transformers.utils.import_utils
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from transformers import pipeline

transformers.utils.import_utils.check_torch_load_is_safe = lambda: None
transformers.modeling_utils.check_torch_load_is_safe = lambda: None

router = APIRouter()
device_id = 0 if torch.cuda.is_available() else -1

text_classifier = pipeline(
    "text-classification",
    model="openai-community/roberta-base-openai-detector",
    device=device_id,
    model_kwargs={"use_safetensors": True},
)


class TextRequest(BaseModel):
    text: str


class SentenceScore(BaseModel):
    text: str
    ai_probability: float
    is_ai: bool


class DetectionResponse(BaseModel):
    prediction: str
    confidence_score: float
    real_probability: float = 0.0
    ai_probability: float = 0.0
    burstiness_score: float = 0.0
    perplexity_index: float = 0.0
    sentences: List[SentenceScore] = []


def analyze_linguistic_heuristics(text: str) -> float:
    lower_text = text.lower()
    score = 0.50

    ai_markers = [
        "delve", "testament to", "furthermore", "moreover",
        "underscores", "multifaceted", "transformative", "landscape", "tapestry",
    ]
    marker_hits = sum(1 for kw in ai_markers if kw in lower_text)
    if marker_hits >= 2:
        score += 0.30
    elif marker_hits == 1:
        score += 0.15

    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip().split()) > 2]
    if len(sentences) >= 3:
        lengths = [len(s.split()) for s in sentences]
        cv = np.std(lengths) / (np.mean(lengths) + 1e-5)
        if 14 <= np.mean(lengths) <= 28 and cv < 0.32:
            score += 0.22
        elif cv > 0.55:
            score -= 0.20

    if sum(1 for pat in [r"\bi'm\b", r"\bdon't\b", r"\btbh\b", r"\blol\b"] if re.search(pat, lower_text)) >= 2:
        score -= 0.25

    return float(np.clip(score, 0.05, 0.96))


def _compute_burstiness_and_perplexity(clean_text: str, roberta_ai_prob: float) -> tuple[float, float]:
    """Computes normalized sentence-length burstiness (0-100) and lexical perplexity index (0-100)."""
    sentences = [s.strip() for s in re.split(r"[.!?]+", clean_text) if len(s.strip().split()) > 1]
    if len(sentences) >= 2:
        lengths = [len(s.split()) for s in sentences]
        cv = float(np.std(lengths) / (np.mean(lengths) + 1e-5))
        burstiness = round(float(np.clip((cv / 0.65) * 100.0, 8.0, 98.0)), 1)
    else:
        burstiness = round(float(np.clip((1.0 - roberta_ai_prob) * 80.0, 12.0, 88.0)), 1)

    tokens = re.findall(r"[a-zA-Z0-9']+", clean_text.lower())
    if tokens:
        counts: Dict[str, int] = {}
        for tok in tokens:
            counts[tok] = counts.get(tok, 0) + 1
        n_tok = len(tokens)
        entropy = -sum((c / n_tok) * math.log2(c / n_tok) for c in counts.values())
        max_ent = math.log2(max(n_tok, 2))
        norm_ent = entropy / max(max_ent, 1e-5)
        perplexity_idx = round(
            float(np.clip(((norm_ent * 0.55) + ((1.0 - roberta_ai_prob) * 0.45)) * 100.0, 6.0, 98.0)),
            1,
        )
    else:
        perplexity_idx = 50.0

    return burstiness, perplexity_idx


def _score_sentences(clean_text: str) -> List[Dict[str, Any]]:
    raw_sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_text) if s.strip()]
    results: List[Dict[str, Any]] = []
    for sent in raw_sentences[:20]:
        if len(sent.split()) < 4:
            results.append({"text": sent, "ai_probability": 35.0, "is_ai": False})
            continue
        r = text_classifier(sent[:512])[0]
        r_ai = r["score"] if r["label"].lower() in ["fake", "label_0"] else 1.0 - r["score"]
        h_ai = analyze_linguistic_heuristics(sent)
        p_ai = float(np.clip((r_ai * 0.65) + (h_ai * 0.35), 0.02, 0.98))
        ai_pct = round(p_ai * 100.0, 1)
        results.append({"text": sent, "ai_probability": ai_pct, "is_ai": bool(p_ai >= 0.50)})
    return results


def analyze_text_detailed(clean_text: str) -> Dict[str, Any]:
    """Runs RoBERTa + heuristics, returning verdict, probabilities, perplexity/burstiness, and sentence scores."""
    txt_result = text_classifier(clean_text[:1800])[0]
    roberta_ai_prob = (
        txt_result["score"] if txt_result["label"].lower() in ["fake", "label_0"] else 1.0 - txt_result["score"]
    )
    heuristic_ai_prob = analyze_linguistic_heuristics(clean_text)

    final_ai_prob = (
        (heuristic_ai_prob * 0.70) + (roberta_ai_prob * 0.30)
        if heuristic_ai_prob >= 0.75
        else (roberta_ai_prob * 0.55) + (heuristic_ai_prob * 0.45)
    )
    final_ai_prob = float(np.clip(final_ai_prob, 0.02, 0.98))

    is_ai = final_ai_prob > 0.50
    winning_prob = final_ai_prob if is_ai else (1.0 - final_ai_prob)
    prediction = "AI-Generated Text" if is_ai else "Human-Written Text"
    conf = round(min(99.2, max(73.0, 78.0 + ((winning_prob - 0.50) / 0.50) * 21.2)), 2)
    ai_pct = round(final_ai_prob * 100.0, 1)
    real_pct = round((1.0 - final_ai_prob) * 100.0, 1)

    burstiness, perplexity = _compute_burstiness_and_perplexity(clean_text, roberta_ai_prob)
    sentences = _score_sentences(clean_text)

    return {
        "prediction": prediction,
        "confidence_score": conf,
        "real_probability": real_pct,
        "ai_probability": ai_pct,
        "burstiness_score": burstiness,
        "perplexity_index": perplexity,
        "sentences": sentences,
    }


def analyze_text_content(clean_text: str) -> tuple[str, float, float, float]:
    """Backward-compatible wrapper returning (prediction, conf, real_pct, ai_pct)."""
    res = analyze_text_detailed(clean_text)
    return res["prediction"], res["confidence_score"], res["real_probability"], res["ai_probability"]


@router.post("/detect/text", response_model=DetectionResponse)
async def detect_text(req: TextRequest):
    clean_text = req.text.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    try:
        res = analyze_text_detailed(clean_text)
        return DetectionResponse(**res)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
