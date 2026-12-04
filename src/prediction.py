
import joblib
import pandas as pd

MODEL_PATH = "src/models/reach_model.pkl"

model = joblib.load(MODEL_PATH)


def predict_reach(post_details):
    input_data = pd.DataFrame([post_details])

    predicted_reach = model.predict(input_data)[0]

    if predicted_reach >= 100000:
        performance = "Viral"
    elif predicted_reach >= 50000:
        performance = "High"
    elif predicted_reach >= 20000:
        performance = "Medium"
    else:
        performance = "Low"

    return {
        "predicted_reach": round(float(predicted_reach)),
        "performance": performance
    }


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

    print(predict_reach(sample_post))
