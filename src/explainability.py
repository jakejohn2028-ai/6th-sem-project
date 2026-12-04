
import joblib
import pandas as pd
import shap

MODEL_PATH = "src/models/reach_model.pkl"
EXPLAINER_PATH = "src/models/shap_explainer.pkl"
FEATURES_PATH = "src/models/feature_names.pkl"

model = joblib.load(MODEL_PATH)
explainer = joblib.load(EXPLAINER_PATH)
feature_names = joblib.load(FEATURES_PATH)


def explain_prediction(post_details):
    input_data = pd.DataFrame([post_details])

    preprocessor = model.named_steps["preprocessor"]
    random_forest = model.named_steps["regressor"]

    transformed_data = preprocessor.transform(input_data)

    shap_values = explainer.shap_values(transformed_data)

    values = shap_values[0]

    explanations = []

    for name, value in zip(feature_names, values):
        explanations.append({
            "feature": name,
            "impact": round(float(value), 3),
            "direction": "Positive" if value > 0 else "Negative"
        })

    explanations.sort(
        key=lambda item: abs(item["impact"]),
        reverse=True
    )

    return explanations[:10]


if __name__ == "__main__":
    sample_post = {
        "Platform": "Instagram",
        "Content_Type": "Image",
        "Topic": "Education",
        "Hashtag_Count": 10,
        "Caption_Length": 150,
        "Image_Video": "Image",
        "Posting_Hour": 18,
        "Post_Month": 12,
        "Post_Day": 4,
        "Followers": 50000,
        "Campaign": "Organic",
        "Sentiment_Score": 0.7
    }

    print("SHAP EXPLANATION")
    print("----------------")

    results = explain_prediction(sample_post)

    for result in results:
        print(result)
