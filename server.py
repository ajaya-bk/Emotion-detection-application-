from flask import Flask, request, jsonify, render_template
from EmotionDetection import emotion_detector

app = Flask(__name__)


@app.route("/")
def index():
    """Serve the main UI page."""
    return render_template("index.html")


@app.route("/emotionDetector", methods=["GET"])
def emotion_detector_route():
    """
    GET /emotionDetector?textToAnalyse=<text>

    Returns JSON:
        { anger, disgust, fear, joy, sadness, dominant_emotion }
    or an error message when input is blank (Task 7).
    """
    text_to_analyse = request.args.get("textToAnalyse", "").strip()

    result = emotion_detector(text_to_analyse)

    # Task 7: surface blank-input / API errors to the caller
    if result["dominant_emotion"] is None:
        return (
            jsonify({"error": "Invalid text! Please try again."}),
            400,
        )

    # Task 3: formatted response string (also returned as JSON for the UI)
    formatted = (
        f"For the given statement, the system response is "
        f"'anger': {result['anger']}, "
        f"'disgust': {result['disgust']}, "
        f"'fear': {result['fear']}, "
        f"'joy': {result['joy']} and "
        f"'sadness': {result['sadness']}. "
        f"The dominant emotion is {result['dominant_emotion']}."
    )

    result["formatted"] = formatted
    return jsonify(result), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)