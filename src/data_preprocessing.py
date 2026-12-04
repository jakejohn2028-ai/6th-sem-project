
import pandas as pd

DATASET_PATH = "src/dataset/social-media-engagement.csv"


def load_data():
    df = pd.read_csv(DATASET_PATH)

    df = df.drop_duplicates().copy()

    df["Posting_Hour"] = pd.to_datetime(
        df["Posting_Time"], format="%H:%M", errors="coerce"
    ).dt.hour

    df["Post_Date"] = pd.to_datetime(
        df["Post_Date"], errors="coerce"
    )

    df["Post_Month"] = df["Post_Date"].dt.month
    df["Post_Day"] = df["Post_Date"].dt.day_of_week

    return df


def prepare_data():
    df = load_data()

    features = [
        "Platform",
        "Content_Type",
        "Topic",
        "Hashtag_Count",
        "Caption_Length",
        "Image_Video",
        "Posting_Hour",
        "Post_Month",
        "Post_Day",
        "Followers",
        "Campaign",
        "Sentiment_Score"
    ]

    X = df[features]
    y = df["Reach"]

    return X, y


if __name__ == "__main__":
    X, y = prepare_data()

    print("DATA PREPROCESSING COMPLETED")
    print("----------------------------")
    print("Rows:", len(X))
    print("Features:", len(X.columns))
    print("Missing values:", X.isnull().sum().sum())
    print("Target:", y.name)
