
import pandas as pd
import re
from pathlib import Path

DATASET_PATH = (
    Path(__file__).resolve().parent
    / "dataset"
    / "Instagram_reach_data.csv"
)


def load_caption_dataset():
    df = pd.read_csv(DATASET_PATH, encoding="cp1252")
    df = df.drop_duplicates().copy()

    df["Caption"] = df["Caption"].fillna("").astype(str)
    df["Hashtags"] = df["Hashtags"].fillna("").astype(str)

    for column in ["Impressions", "Likes", "Comments", "Shares", "Saves"]:
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)

    df["Caption_Length"] = df["Caption"].apply(lambda x: len(x.split()))

    df["Hashtag_Count"] = df["Hashtags"].apply(
        lambda x: len(re.findall(r"#\w+", x))
    )

    df["Engagement"] = (
        df["Likes"] + df["Comments"] + df["Shares"] + df["Saves"]
    )

    df["Has_CTA"] = df["Caption"].apply(
        lambda x: any(
            phrase in x.lower()
            for phrase in [
                "join", "follow", "click", "learn more",
                "check out", "download", "save",
                "discover", "get started", "try", "link in bio"
            ]
        )
    )

    return df


def analyze_caption_patterns():
    df = load_caption_dataset()

    return {
        "total_captions": int(len(df)),
        "average_caption_length": round(float(df["Caption_Length"].mean()), 2),
        "average_hashtag_count": round(float(df["Hashtag_Count"].mean()), 2),
        "average_impressions": round(float(df["Impressions"].mean()), 2),
        "average_engagement": round(float(df["Engagement"].mean()), 2),
        "caption_length_correlation": round(
            float(df["Caption_Length"].corr(df["Impressions"])), 3
        ),
        "hashtag_count_correlation": round(
            float(df["Hashtag_Count"].corr(df["Impressions"])), 3
        )
    }


def get_caption_insights():
    df = load_caption_dataset()

    caption_correlation = df["Caption_Length"].corr(df["Impressions"])
    hashtag_correlation = df["Hashtag_Count"].corr(df["Impressions"])

    top_captions = df.nlargest(5, "Impressions")
    low_captions = df.nsmallest(5, "Impressions")

    high_performance_examples = []

    for _, row in top_captions.iterrows():
        high_performance_examples.append({
            "caption": row["Caption"][:250],
            "impressions": int(row["Impressions"]),
            "engagement": int(row["Engagement"]),
            "caption_length": int(row["Caption_Length"]),
            "hashtag_count": int(row["Hashtag_Count"]),
            "has_cta": bool(row["Has_CTA"])
        })

    low_performance_examples = []

    for _, row in low_captions.iterrows():
        low_performance_examples.append({
            "caption": row["Caption"][:250],
            "impressions": int(row["Impressions"]),
            "engagement": int(row["Engagement"]),
            "caption_length": int(row["Caption_Length"]),
            "hashtag_count": int(row["Hashtag_Count"]),
            "has_cta": bool(row["Has_CTA"])
        })

    return {
        "dataset_size": int(len(df)),
        "average_caption_length": round(float(df["Caption_Length"].mean()), 2),
        "average_hashtag_count": round(float(df["Hashtag_Count"].mean()), 2),
        "caption_length_correlation": round(float(caption_correlation), 3),
        "hashtag_count_correlation": round(float(hashtag_correlation), 3),
        "caption_length_recommendation": (
            "Consider testing shorter captions."
            if caption_correlation < 0
            else "Test different caption lengths."
        ),
        "hashtag_recommendation": (
            "Consider testing fewer hashtags."
            if hashtag_correlation < 0
            else "Test different numbers of relevant hashtags."
        ),
        "high_performing_cta_percentage": round(
            float(top_captions["Has_CTA"].mean() * 100), 1
        ),
        "overall_cta_percentage": round(
            float(df["Has_CTA"].mean() * 100), 1
        ),
        "high_performance_examples": high_performance_examples,
        "low_performance_examples": low_performance_examples,
        "interpretation": (
            "These are exploratory patterns from a small historical "
            "dataset. They do not establish causation or guarantee "
            "future post performance."
        )
    }


if __name__ == "__main__":
    print("CAPTION INSIGHTS")
    print("----------------")
    print(get_caption_insights())
