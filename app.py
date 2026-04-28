import streamlit as st
from transformers import (
    pipeline,
    T5Tokenizer,
    T5ForConditionalGeneration
)
from newspaper import Article
import torch

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="AI News Summarizer",
    page_icon="📰",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------
st.markdown("""
<style>
.main {
    padding-top: 1rem;
}
.bigtitle {
    font-size: 2.5rem;
    font-weight: 800;
    margin-bottom: 0rem;
}
.subtitle {
    color: #9ca3af;
    margin-bottom: 1rem;
}
.card {
    background: #111827;
    padding: 1rem;
    border-radius: 18px;
    border: 1px solid #374151;
}
.metric {
    padding: 0.8rem;
    border-radius: 14px;
    background: #1f2937;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------
@st.cache_resource
def load_models():
    # Fine-tuned summarizer
    tokenizer = T5Tokenizer.from_pretrained("t5-small")
    model = T5ForConditionalGeneration.from_pretrained("./news_model")

    # Sentiment model
    sentiment_model = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )

    # Category model
    classifier = pipeline("zero-shot-classification")

    return tokenizer, model, sentiment_model, classifier


tokenizer, model, sentiment_model, classifier = load_models()

labels = [
    "Politics",
    "Sports",
    "Technology",
    "Business",
    "Entertainment",
    "World"
]

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.markdown(
    "<div class='bigtitle'>📰 AI News Summarizer</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Summarize news, detect sentiment, and classify category instantly.</div>",
    unsafe_allow_html=True
)

# --------------------------------------------------
# INPUT UI
# --------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    input_mode = st.radio(
        "Choose Input Type",
        ["URL", "Text"],
        horizontal=True
    )

with col2:
    summary_type = st.radio(
        "Summary Type",
        ["Short", "Detailed"],
        horizontal=True
    )

text = ""
url = ""

if input_mode == "URL":
    url = st.text_input(
        "🔗 Enter News URL",
        placeholder="https://example.com/article"
    )
else:
    text = st.text_area(
        "📝 Paste Article Text",
        height=250,
        placeholder="Paste article here..."
    )

# --------------------------------------------------
# MAIN BUTTON
# --------------------------------------------------
if st.button("🚀 Analyze", use_container_width=True):

    with st.spinner("Analyzing article..."):

        # ---------------- URL EXTRACTION ----------------
        if input_mode == "URL":
            if url.strip():
                try:
                    article = Article(url)
                    article.download()
                    article.parse()
                    text = article.text
                except Exception:
                    st.error("Could not extract article from URL.")
                    st.stop()

        # ---------------- VALIDATION ----------------
        if not text.strip():
            st.warning("Please provide valid article text.")
            st.stop()

        # Clean text
        clean_text = " ".join(text.split())

        # Summary length settings
        if summary_type == "Short":
            max_len = 80
            min_len = 45
        else:
            max_len = 170
            min_len = 100

        # ---------------- SUMMARIZATION ----------------
        input_text = "summarize: " + clean_text[:1000]

        inputs = tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        with torch.no_grad():
            summary_ids = model.generate(
                inputs["input_ids"],
                max_length=max_len,
                min_length=min_len,
                num_beams=4,
                no_repeat_ngram_size=3,
                repetition_penalty=2.0,
                early_stopping=True
            )

        summary = tokenizer.decode(
            summary_ids[0],
            skip_special_tokens=True
        )

        # ---------------- SENTIMENT ----------------
        sentiment_result = sentiment_model(clean_text[:512])[0]
        sentiment = sentiment_result["label"]

        # ---------------- CATEGORY ----------------
        category_result = classifier(
            clean_text[:512],
            candidate_labels=labels
        )
        category = category_result["labels"][0]

        # ---------------- READ TIME ----------------
        words = len(clean_text.split())
        read_time = max(1, round(words / 200))

        # --------------------------------------------------
        # OUTPUT
        # --------------------------------------------------
        a, b, c = st.columns(3)

        a.markdown(
            f"<div class='metric'><h4>🏷️ Category</h4><p>{category}</p></div>",
            unsafe_allow_html=True
        )

        b.markdown(
            f"<div class='metric'><h4>😊 Sentiment</h4><p>{sentiment}</p></div>",
            unsafe_allow_html=True
        )

        c.markdown(
            f"<div class='metric'><h4>⏱️ Read Time</h4><p>{read_time} min</p></div>",
            unsafe_allow_html=True
        )

        st.markdown("### ✨ Summary")

        st.markdown(
            f"<div class='card'>{summary}</div>",
            unsafe_allow_html=True
        )