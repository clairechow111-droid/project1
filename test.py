import streamlit as st
import requests
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline
import google.generativeai as genai

NEWS_API_KEY = st.secrets["news"]
GEMINI_API_KEY = st.secrets["gemini"]

@st.cache_resource(show_spinner=False)
def load_models():
    model = SentenceTransformer('all-MiniLM-L6-v2')
    sentiment_analyzer = pipeline("sentiment-analysis")
    return model, sentiment_analyzer

def get_news(topic, api_key, page_size=10):
    url = 'https://newsapi.org/v2/everything'
    params = {
        'q': topic,
        'sortBy': 'publishedAt',
        'pageSize': page_size,
        'language': 'en',
        'apiKey': api_key
    }
    response = requests.get(url, params=params)
    data = response.json()
    if data.get('status') != 'ok':
        return []
    return data['articles']

def analyze_articles(articles):
    model, sentiment_analyzer = load_models()
    titles = [article['title'] for article in articles]
    descriptions = [article.get('description', '') or '' for article in articles]
    texts = [f"{title}. {desc}" for title, desc in zip(titles, descriptions)]
    sentiments = sentiment_analyzer(texts)

    sentiment_summary = {"POSITIVE": 0, "NEGATIVE": 0, "NEUTRAL": 0, "total": len(sentiments)}
    for s in sentiments:
        label = s['label'].upper()
        if label in sentiment_summary:
            sentiment_summary[label] += 1
        else:
            sentiment_summary["NEUTRAL"] += 1

    embeddings = model.encode(titles, convert_to_tensor=True)
    similarity_matrix = util.cos_sim(embeddings, embeddings)
    return sentiments, sentiment_summary, similarity_matrix

def call_gemini_api(sentiment_summary, topic, gemini_api_key):
    genai.configure(api_key=gemini_api_key)
    prompt = (
        f"Given the following sentiment summary for recent news about '{topic}':\n"
        f"- Positive articles: {sentiment_summary['POSITIVE']}\n"
        f"- Negative articles: {sentiment_summary['NEGATIVE']}\n"
        f"- Neutral articles: {sentiment_summary['NEUTRAL']}\n"
        "What is the likely impact of this news sentiment on the market and consumer behavior? "
        "Please give an accurate and detailed analysis of what this news could mean on the finance market."
        "Present the response in a neat and readable way for readability."
    )
    try:
        model = genai.GenerativeModel('models/gemini-2.5-flash')
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"[Gemini API error: {str(e)}]"

# streamlit
st.set_page_config(page_title="News Sentiment & Gemini Prediction", layout="wide")
st.title("Live News Sentiment & Market Impact Prediction")

topic = st.text_input("Enter a topic", "TESLA")
page_size = st.slider("How many articles?", 3, 20, 10)

if st.button("Fetch News & Analyze"):
    with st.spinner("Fetching news..."):
        articles = get_news(topic, NEWS_API_KEY, page_size=page_size)
        st.sidebar.header(f"News on '{topic}'")
        if not articles:
            st.sidebar.warning("No news articles found.")
        else:
            for idx, article in enumerate(articles, 1):
                st.sidebar.markdown(f"**{idx}. [{article['title']}]({article['url']})**")
                if article.get('description'):

                    with st.sidebar.expander("Description", expanded=False):
                        st.write(article['description'])

        with st.spinner("Analyzing sentiment..."):
            sentiments, sentiment_summary, similarity_matrix = analyze_articles(articles)

        st.subheader("Market Impact")
        with st.spinner("Predicting..."):
            gemini_prediction = call_gemini_api(sentiment_summary, topic, GEMINI_API_KEY)
        st.markdown(f"**Market Insight:**\n\n{gemini_prediction}")

else:
    st.info("Enter a topic and click 'Fetch News & Analyze' to begin.")