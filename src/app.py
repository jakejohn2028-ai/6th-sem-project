
from flask import Flask, render_template, request, jsonify
from pathlib import Path
from dotenv import load_dotenv
from datetime import datetime
import re

from prediction import predict_reach
from explainability import explain_prediction
from caption_generator import (
    generate_standard_caption,
    generate_shap_guided_caption
)
from caption_analyzer import get_caption_insights
from database import (
    initialize_database,
    save_prediction,
    update_actual_reach,
    get_performance_history
)

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static")
)

initialize_database()


def convert_day(value):
    if isinstance(value, int):
        return value

    days = {
        "Monday": 0,
        "Tuesday": 1,
        "Wednesday": 2,
        "Thursday": 3,
        "Friday": 4,
        "Saturday": 5,
        "Sunday": 6
    }

    return days.get(str(value).capitalize(), datetime.now().weekday())


def prepare_post_details(data):
    return {
        "Platform": data.get("platform", "Instagram"),
        "Content_Type": data.get("content_category", "General"),
        "Topic": data.get("topic", data.get("content_category", "General")),
        "Hashtag_Count": int(data.get("hashtags_count", 10)),
        "Caption_Length": int(data.get("caption_length", 150)),
        "Image_Video": data.get("media_type", "Image"),
        "Posting_Hour": int(data.get("post_hour", 18)),
        "Post_Month": int(data.get("post_month", datetime.now().month)),
        "Post_Day": convert_day(data.get("day_of_week", datetime.now().weekday())),
        "Followers": int(data.get("follower_count", 10000)),
        "Campaign": data.get("campaign", "Organic"),
        "Sentiment_Score": float(data.get("sentiment_score", 0.0))
    }


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json() or {}
        post_details = prepare_post_details(data)

        result = predict_reach(post_details)
        shap_values = explain_prediction(post_details)

        prediction_id = save_prediction(
            data.get("post_name", "Untitled Post"),
            result["predicted_reach"]
        )

        return jsonify({
            "prediction_id": prediction_id,
            "predicted_reach": result["predicted_reach"],
            "performance_bucket": result["performance"],
            "shap_values": shap_values,
            "explanation": shap_values
        })

    except Exception as e:
        app.logger.exception("Prediction failed")
        return jsonify({"error": str(e)}), 500


@app.route("/optimize-caption", methods=["POST"])
def optimize_caption():
    try:
        data = request.get_json() or {}

        caption = data.get("caption", "").strip()
        style = data.get("style", "Engaging")
        language = data.get("language", "English")

        if not caption:
            return jsonify({"error": "Please enter a caption."}), 400

        shap_insights = data.get("shap_insights") or []
        caption_insights = get_caption_insights()

        standard_caption = generate_standard_caption(
            caption,
            style=style,
            language=language
        )

        guided_caption = generate_shap_guided_caption(
            caption,
            shap_insights,
            caption_insights,
            style=style,
            language=language
        )

        if not standard_caption:
            raise ValueError("Standard AI returned an empty caption.")

        if not guided_caption:
            raise ValueError("SHAP-guided AI returned an empty caption.")

        return jsonify({
            "original_caption": caption,
            "standard_caption": standard_caption,
            "shap_guided_caption": guided_caption,
            "optimized_caption": guided_caption
        })

    except Exception as e:
        app.logger.exception("Caption optimization failed")
        return jsonify({"error": str(e)}), 500


@app.route("/analyze-caption", methods=["POST"])
def analyze_caption():
    try:
        data = request.get_json() or {}
        caption = data.get("caption", "").strip()

        if not caption:
            return jsonify({"error": "Please enter a caption."}), 400

        words = re.findall(r"\b\w+\b", caption)
        sentences = [s for s in re.split(r"[.!?]+", caption) if s.strip()]

        word_count = len(words)
        sentence_count = max(len(sentences), 1)
        average_sentence_length = word_count / sentence_count

        readability = (
            "Easy" if average_sentence_length <= 12
            else "Moderate" if average_sentence_length <= 20
            else "Difficult"
        )

        positive_words = {
            "great", "good", "love", "amazing", "best",
            "success", "happy", "learn", "discover", "improve"
        }

        negative_words = {
            "bad", "worst", "fail", "problem", "difficult",
            "hate", "poor", "wrong"
        }

        lower_words = [word.lower() for word in words]

        positive = sum(word in positive_words for word in lower_words)
        negative = sum(word in negative_words for word in lower_words)

        sentiment = (
            "Positive" if positive > negative
            else "Negative" if negative > positive
            else "Neutral"
        )

        hashtags = re.findall(r"#\w+", caption)

        has_call_to_action = any(
            phrase in caption.lower()
            for phrase in [
                "click", "follow", "share", "comment",
                "try", "learn more", "check out"
            ]
        )

        return jsonify({
            "readability": readability,
            "sentiment": sentiment,
            "structure": {
                "word_count": word_count,
                "sentence_count": sentence_count,
                "average_sentence_length": round(average_sentence_length, 2),
                "hashtag_count": len(hashtags),
                "has_question": "?" in caption,
                "has_call_to_action": has_call_to_action
            }
        })

    except Exception as e:
        app.logger.exception("Caption analysis failed")
        return jsonify({"error": str(e)}), 500


@app.route("/recommendations", methods=["POST"])
def recommendations():
    try:
        data = request.get_json() or {}
        recommendation_type = data.get("type", "improvements")

        insights = get_caption_insights()

        recommendations = {
            "hashtags": [
                "Use relevant hashtags related to your content.",
                "Avoid excessive or unrelated hashtags.",
                "Combine broad and niche-specific hashtags."
            ],
            "strategy": [
                "Experiment with different posting hours.",
                "Compare image and video content performance.",
                "Track actual reach after publishing."
            ],
            "improvements": [
                "Use a clear opening sentence.",
                "Include a relevant call to action.",
                "Keep the caption focused on one main idea.",
                "Use relevant hashtags."
            ]
        }

        return jsonify({
            "recommendations": recommendations.get(
                recommendation_type,
                recommendations["improvements"]
            ),
            "dataset_insights": insights
        })

    except Exception as e:
        app.logger.exception("Recommendations failed")
        return jsonify({"error": str(e)}), 500


@app.route("/performance", methods=["GET", "POST"])
def performance():
    try:
        if request.method == "POST":
            data = request.get_json() or {}

            post_name = data.get("post_name", "Untitled Post")
            predicted_reach = data.get("predicted_reach")

            if predicted_reach is None:
                return jsonify({
                    "error": "Predicted reach is required."
                }), 400

            post_id = save_prediction(
                post_name,
                int(predicted_reach)
            )

            actual_reach = data.get("actual_reach")

            if actual_reach is not None:
                update_actual_reach(
                    post_id,
                    int(actual_reach)
                )

            return jsonify({
                "message": "Performance record saved.",
                "post_id": post_id
            })

        history = get_performance_history()

        records = [
            {
                "id": row[0],
                "post_name": row[1],
                "predicted_reach": row[2],
                "actual_reach": row[3],
                "prediction_date": row[4],
                "actual_reach_date": row[5],
                "difference": row[6]
            }
            for row in history
        ]

        return jsonify({
            "history": records,
            "total_records": len(records)
        })

    except Exception as e:
        app.logger.exception("Performance history failed")
        return jsonify({"error": str(e)}), 500


@app.route("/performance/<int:post_id>", methods=["PUT"])
def update_performance(post_id):
    try:
        data = request.get_json() or {}

        if data.get("actual_reach") is None:
            return jsonify({
                "error": "Actual reach is required."
            }), 400

        actual_reach = int(data.get("actual_reach"))

        if actual_reach < 0:
            return jsonify({
                "error": "Actual reach cannot be negative."
            }), 400

        updated = update_actual_reach(post_id, actual_reach)

        if not updated:
            return jsonify({
                "error": "Prediction record not found."
            }), 404

        return jsonify({
            "message": "Actual reach updated successfully."
        })

    except Exception as e:
        app.logger.exception("Actual reach update failed")
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
