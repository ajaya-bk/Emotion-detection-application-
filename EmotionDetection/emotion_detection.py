"""
emotion_detection.py
--------------------
Task 2 & 3: Calls the Watson NLP Emotion-Predict endpoint and formats output.
Task 7: Incorporates error handling for blank / invalid input.
"""

import json
import requests


# ---------------------------------------------------------------------------
# Watson NLP endpoint (IBM Cloud – Emotion Predict)
# ---------------------------------------------------------------------------
WATSON_URL = (
    "https://sn-watson-emotion.labs.skills.network/v1/watson.runtime.nlp.v1/"
    "NlpService/EmotionPredict"
)
HEADERS = {"grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"}


def emotion_detector(text_to_analyse: str) -> dict:
    """
    Analyse *text_to_analyse* and return a formatted emotion dictionary.

    Returns
    -------
    dict with keys:
        anger, disgust, fear, joy, sadness  – float scores (or None on error)
        dominant_emotion                    – str label  (or None on error)

    Raises
    ------
    No exceptions are raised; errors surface via None values so callers
    can handle them cleanly (Task 7).
    """
    # ── Task 7: blank-input guard ──────────────────────────────────────────
    if not text_to_analyse or not text_to_analyse.strip():
        return {
            "anger": None,
            "disgust": None,
            "fear": None,
            "joy": None,
            "sadness": None,
            "dominant_emotion": None,
        }

    payload = {"raw_document": {"text": text_to_analyse}}

    try:
        response = requests.post(WATSON_URL, json=payload, headers=HEADERS, timeout=10)
    except requests.exceptions.RequestException:
        # Network / timeout error – return None values
        return {
            "anger": None,
            "disgust": None,
            "fear": None,
            "joy": None,
            "sadness": None,
            "dominant_emotion": None,
        }

    # ── Task 7: HTTP-level error handling ─────────────────────────────────
    if response.status_code == 400:
        return {
            "anger": None,
            "disgust": None,
            "fear": None,
            "joy": None,
            "sadness": None,
            "dominant_emotion": None,
        }

    if response.status_code != 200:
        return {
            "anger": None,
            "disgust": None,
            "fear": None,
            "joy": None,
            "sadness": None,
            "dominant_emotion": None,
        }

    # ── Task 3: Format the output ──────────────────────────────────────────
    try:
        response_json = response.json()
        emotions: dict = (
            response_json["emotionPredictions"][0]["emotion"]
        )
    except (KeyError, IndexError, json.JSONDecodeError):
        return {
            "anger": None,
            "disgust": None,
            "fear": None,
            "joy": None,
            "sadness": None,
            "dominant_emotion": None,
        }

    anger   = emotions.get("anger",   0.0)
    disgust = emotions.get("disgust", 0.0)
    fear    = emotions.get("fear",    0.0)
    joy     = emotions.get("joy",     0.0)
    sadness = emotions.get("sadness", 0.0)

    dominant_emotion = max(
        {"anger": anger, "disgust": disgust, "fear": fear,
         "joy": joy, "sadness": sadness},
        key=lambda k: {"anger": anger, "disgust": disgust, "fear": fear,
                        "joy": joy, "sadness": sadness}[k],
    )

    return {
        "anger":            anger,
        "disgust":          disgust,
        "fear":             fear,
        "joy":              joy,
        "sadness":          sadness,
        "dominant_emotion": dominant_emotion,
    }