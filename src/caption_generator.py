
import os
import json
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

client = Groq(api_key=api_key)


def format_insights(insights):
    if not insights:
        return "No insights available."

    return json.dumps(
        insights,
        indent=2,
        ensure_ascii=False,
        default=str
    )


def extract_caption_features(shap_insights):
    relevant_features = [
        "Caption_Length",
        "Hashtag_Count",
        "Sentiment_Score"
    ]

    filtered = []

    for item in shap_insights or []:
        feature = item.get("feature", "")

        if any(name in feature for name in relevant_features):
            filtered.append(item)

    return filtered


def request_caption(prompt):
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a professional social media caption "
                    "optimization assistant. Always return a completed caption."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.7,
        max_tokens=500
    )

    content = response.choices[0].message.content

    return content.strip() if content else ""


def generate_caption(
    original_caption,
    style="Engaging",
    language="English",
    shap_insights=None,
    caption_insights=None
):
    guided = shap_insights is not None or caption_insights is not None

    if guided:
        relevant_shap = extract_caption_features(shap_insights)

        shap_text = format_insights(relevant_shap)
        dataset_text = format_insights(caption_insights)

        prompt = f"""
You are an expert social media caption optimization assistant.

Create a meaningfully improved caption using explainable
machine learning insights and historical caption data.

ORIGINAL CAPTION:
{original_caption}

WRITING STYLE:
{style}

OUTPUT LANGUAGE:
{language}

RELEVANT SHAP EXPLANATIONS:
{shap_text}

HISTORICAL CAPTION INSIGHTS:
{dataset_text}

OPTIMIZATION INSTRUCTIONS:

1. Preserve the original message and factual meaning.

2. Use relevant SHAP insights:
   - Caption_Length can guide caption length.
   - Sentiment_Score can guide emotional tone.
   - Hashtag_Count can guide hashtag usage.

3. Positive SHAP contributions indicate an increase relative
   to the model baseline. Negative contributions indicate a
   decrease. These are model explanations, not causal effects.

4. Ignore non-caption features such as followers, platform
   and posting time when rewriting the caption.

5. Examine historical high-performing and low-performing
   examples for useful writing patterns.

6. Consider historical correlations as exploratory observations,
   not guaranteed rules.

7. Improve clarity, structure, readability and engagement.

8. Include a natural call to action when appropriate.

9. Use relevant hashtags only. Avoid unnecessary hashtags.

10. Do not invent discounts, offers, statistics or benefits.

11. Do not simply copy the original caption or historical examples.

12. Follow the requested writing style and language.

Return only one complete, optimized caption.
Do not explain your reasoning or mention SHAP.
"""

    else:
        prompt = f"""
You are an expert social media caption writer.

Improve the following caption.

ORIGINAL CAPTION:
{original_caption}

WRITING STYLE:
{style}

OUTPUT LANGUAGE:
{language}

Instructions:
1. Preserve the original meaning.
2. Make the caption engaging and clear.
3. Use a suitable call to action when appropriate.
4. Avoid unnecessary hashtags.
5. Do not invent facts or statistics.
6. Return only the improved caption.
"""

    content = request_caption(prompt)

    if not content and guided:
        retry_prompt = f"""
Generate one complete, improved social media caption.

Original caption:
{original_caption}

Writing style: {style}
Output language: {language}

Use these SHAP insights:
{shap_text}

Use these historical caption insights:
{dataset_text}

Preserve the original meaning. Apply relevant caption-related
insights to improve clarity, tone, structure and hashtags.
Do not invent facts, offers or statistics.

Return only the finished caption. Do not return an explanation.
"""

        content = request_caption(retry_prompt)

    if not content:
        raise ValueError(
            "Groq returned an empty caption after retrying. "
            "Please try again."
        )

    return content


def generate_standard_caption(
    original_caption,
    style="Engaging",
    language="English"
):
    return generate_caption(
        original_caption,
        style=style,
        language=language
    )


def generate_shap_guided_caption(
    original_caption,
    shap_insights,
    caption_insights,
    style="Engaging",
    language="English"
):
    return generate_caption(
        original_caption,
        style=style,
        language=language,
        shap_insights=shap_insights,
        caption_insights=caption_insights
    )
