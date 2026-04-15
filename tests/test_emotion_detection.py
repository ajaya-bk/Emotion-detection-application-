"""
test_emotion_detection.py
--------------------------
Task 5: Unit tests for the emotion_detector function.
"""

import unittest
from unittest.mock import patch, MagicMock
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from EmotionDetection.emotion_detection import emotion_detector


class TestEmotionDetector(unittest.TestCase):
    """Unit tests covering the five core emotions + edge cases."""

    def _mock_response(self, emotion_scores: dict, status_code: int = 200):
        """Helper: build a mock requests.Response with Watson-shaped JSON."""
        mock_resp = MagicMock()
        mock_resp.status_code = status_code
        mock_resp.json.return_value = {
            "emotionPredictions": [{"emotion": emotion_scores}]
        }
        return mock_resp

    # ── Happy-path tests ───────────────────────────────────────────────────

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_joy_is_dominant(self, mock_post):
        """Statement expressing joy → dominant_emotion == 'joy'."""
        mock_post.return_value = self._mock_response(
            {"anger": 0.01, "disgust": 0.01, "fear": 0.01,
             "joy": 0.97, "sadness": 0.01}
        )
        result = emotion_detector("I am so happy today!")
        self.assertEqual(result["dominant_emotion"], "joy")

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_anger_is_dominant(self, mock_post):
        """Statement expressing anger → dominant_emotion == 'anger'."""
        mock_post.return_value = self._mock_response(
            {"anger": 0.88, "disgust": 0.04, "fear": 0.02,
             "joy": 0.03, "sadness": 0.03}
        )
        result = emotion_detector("I am really angry right now!")
        self.assertEqual(result["dominant_emotion"], "anger")

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_disgust_is_dominant(self, mock_post):
        """Statement expressing disgust → dominant_emotion == 'disgust'."""
        mock_post.return_value = self._mock_response(
            {"anger": 0.05, "disgust": 0.85, "fear": 0.03,
             "joy": 0.02, "sadness": 0.05}
        )
        result = emotion_detector("I feel disgusted by this.")
        self.assertEqual(result["dominant_emotion"], "disgust")

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_fear_is_dominant(self, mock_post):
        """Statement expressing fear → dominant_emotion == 'fear'."""
        mock_post.return_value = self._mock_response(
            {"anger": 0.02, "disgust": 0.02, "fear": 0.91,
             "joy": 0.02, "sadness": 0.03}
        )
        result = emotion_detector("I am so scared of losing my job.")
        self.assertEqual(result["dominant_emotion"], "fear")

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_sadness_is_dominant(self, mock_post):
        """Statement expressing sadness → dominant_emotion == 'sadness'."""
        mock_post.return_value = self._mock_response(
            {"anger": 0.02, "disgust": 0.02, "fear": 0.03,
             "joy": 0.02, "sadness": 0.91}
        )
        result = emotion_detector("I feel so sad and hopeless.")
        self.assertEqual(result["dominant_emotion"], "sadness")

    # ── Edge-case / error-handling tests (Task 7) ─────────────────────────

    def test_blank_input_returns_none(self):
        """Blank string → all None values (no API call made)."""
        result = emotion_detector("")
        self.assertIsNone(result["dominant_emotion"])
        self.assertIsNone(result["anger"])

    def test_whitespace_only_returns_none(self):
        """Whitespace-only string → same as blank."""
        result = emotion_detector("   ")
        self.assertIsNone(result["dominant_emotion"])

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_http_400_returns_none(self, mock_post):
        """HTTP 400 from Watson → all None values."""
        mock_post.return_value = self._mock_response({}, status_code=400)
        result = emotion_detector("some text")
        self.assertIsNone(result["dominant_emotion"])

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_network_error_returns_none(self, mock_post):
        """Network error → all None values (no exception propagated)."""
        import requests as req
        mock_post.side_effect = req.exceptions.ConnectionError("timeout")
        result = emotion_detector("some text")
        self.assertIsNone(result["dominant_emotion"])

    # ── Output-format tests (Task 3) ──────────────────────────────────────

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_all_emotion_keys_present(self, mock_post):
        """Result dict always contains all five emotion keys."""
        mock_post.return_value = self._mock_response(
            {"anger": 0.1, "disgust": 0.1, "fear": 0.1,
             "joy": 0.6, "sadness": 0.1}
        )
        result = emotion_detector("I love this product!")
        for key in ("anger", "disgust", "fear", "joy", "sadness", "dominant_emotion"):
            self.assertIn(key, result)

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_scores_are_floats(self, mock_post):
        """Emotion scores should be numeric (float or int)."""
        mock_post.return_value = self._mock_response(
            {"anger": 0.05, "disgust": 0.05, "fear": 0.05,
             "joy": 0.80, "sadness": 0.05}
        )
        result = emotion_detector("Wonderful experience!")
        for key in ("anger", "disgust", "fear", "joy", "sadness"):
            self.assertIsInstance(result[key], (int, float))


if __name__ == "__main__":
    unittest.main(verbosity=2)