
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import Normalizer

st.set_page_config(page_title="Netflix Clustering", page_icon="🎬", layout="wide")

PALETTE = ["#E50914", "#1F77B4", "#FF7F0E", "#2CA02C", "#9467BD", "#8C564B",
           "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF", "#AEC7E8", "#FFBB78"]
RATING_MAP = {"TV-MA": "Adults", "R": "Adults", "NC-17": "Adults",
              "TV-14": "Teens", "PG-13": "Teens",
              "TV-PG": "Older Kids", "PG": "Older Kids", "TV-Y7": "Older Kids", "TV-Y7-FV": "Older Kids",
              "TV-G": "Kids", "G": "Kids", "TV-Y": "Kids"}
MODEL_NAMES = {"KMeans": "K-Means", "AgglomerativeClustering": "Agglomerative",
               "GaussianMixture": "Gaussian Mixture"}
EXAMPLES = {
    " Crime": "A detective investigates a series of murders in a small village",
    " Stand-up": "A stand-up comedian tells live jokes about family life to a big audience",
    " Kids": "Animated adventure for kids about talking animals and friendship",
    " Documentary": "A documentary about nature and the true history of our planet",
}


# ----------------------------------------------------------------------------
# Small helper functions
# ----------------------------------------------------------------------------
def md_safe(text):
    """stop special characters ($ * _ # etc) in the data from changing the markdown formatting"""
    return re.sub(r"([\\`*_\[\]#$<>~|])", r"\\\1", str(text))


def chips(items):
    """shows a list of words as small code style tags"""
    return " ".join("`" + str(i).strip().replace("`", "'") + "`" for i in items)


# same text cleaning steps that were used in the notebook (needed only for the "Cluster a New Title" tab,
# the titles of the dataset already have a clean_content column in the csv)
STOP_WORDS = set(ENGLISH_STOP_WORDS)
STOP_WORDS.add("unknown")
CONTRACTION_MAP = {"won't": "will not", "can't": "can not", "n't": " not", "'re": " are",
                   "'ve": " have", "'ll": " will", "'d": " would", "'m": " am"}
REPHRASE_MAP = {"tv": "television", "sci": "science", "fi": "fiction", "docuseries": "documentary series"}


@st.cache_resource(show_spinner=False)
def get_lemmatizer():
    """WordNet lemmatizer from nltk (if nltk is not available the words are used as they are)"""
    try:
        import nltk
        from nltk.stem import WordNetLemmatizer
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("tests")
        return lemmatizer.lemmatize
    except Exception:
        return lambda w: w


def clean_text(text):
    text = str(text).replace("\u2019", "'")
    for short, full in CONTRACTION_MAP.items():
        text = re.sub(re.escape(short), full, text, flags=re.IGNORECASE)
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\b(?:https?|www)\w*\b", " ", text)
    text = re.sub(r"\w*\d\w*", " ", text)
    words = [w for w in text.split() if w not in STOP_WORDS and len(w) > 1]
    words = [REPHRASE_MAP.get(w, w) for w in words]
    lemmatize = get_lemmatizer()
    return " ".join(lemmatize(w) for w in words)


def make_content(type_, genres, description, country, rating, director, cast):
    """same joining of the text columns as in the notebook (genres two times)"""
    return (type_ + " " + genres + " " + genres + " " + description + " " +
            country + " " + rating + " " + director + " " + cast)


BASE = Path(__file__).resolve().parent
SEARCH_DIRS = [BASE, BASE / "app_files"]


def find_file(name):
    for folder in SEARCH_DIRS:
        path = folder / name
        if path.exists():
            return path
    return None


# ----------------------------------------------------------------------------
# Loading data and model files (cached so the app stays fast)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading data...")
def load_data(path, mtime):
    df = pd.read_csv(path)

    for col in ["director", "cast", "country"]:
        df[col] = df[col].fillna("Unknown").astype(str)
    df["rating"] = df["rating"].fillna("Unknown").astype(str)
    df["listed_in"] = df["listed_in"].fillna("Unknown").astype(str)
    df["description"] = df["description"].fillna("").astype(str)
    if "clean_content" in df.columns:
        df["clean_content"] = df["clean_content"].fillna("").astype(str)
    df["title"] = df["title"].fillna("Untitled").astype(str)

    df["date_added"] = pd.to_datetime(df["date_added"], errors="coerce")
    rel = pd.to_numeric(df["release_year"], errors="coerce")
    df["release_year"] = rel.fillna(rel.median()).astype(int)
    df["year_added"] = df["date_added"].dt.year.fillna(df["release_year"]).astype(int)
    df["month_name"] = df["date_added"].dt.month_name().fillna("Unknown")

    if "duration_num" not in df.columns:
        df["duration_num"] = df["duration"].astype(str).str.extract(r"(\d+)")[0].astype(float)
    if "target_age" not in df.columns:
        df["target_age"] = df["rating"].map(RATING_MAP).fillna("Unrated")

    df["countries"] = df["country"].apply(lambda s: [c.strip() for c in s.split(",") if c.strip()])
    df["cluster"] = df["cluster"].astype(int)
    return df.reset_index(drop=True)


@st.cache_resource(show_spinner="Preparing the model (only the first time)...")
def load_model(_df, mtime):
    content = make_content(_df["type"], _df["listed_in"], _df["description"], _df["country"],
                           _df["rating"], _df["director"], _df["cast"])
    if "clean_content" in _df.columns:
        clean = _df["clean_content"]          # saved by the notebook, so it is exactly the same text
    else:
        clean = content.apply(clean_text)

    tfidf = svd = X = tfidf_matrix = fitted = None
    source = "rebuilt from the csv file"

    # first try the joblib file saved from the notebook
    model_path = find_file("netflix_cluster_model.joblib")
    if model_path:
        try:
            saved = joblib.load(model_path)
            tfidf, svd, fitted = saved["tfidf"], saved["svd"], saved.get("model")
            tfidf_matrix = tfidf.transform(clean)
            X = Normalizer().fit_transform(svd.transform(tfidf_matrix))
            source = "saved model file (netflix_cluster_model.joblib)"
        except Exception:
            tfidf = svd = X = tfidf_matrix = fitted = None

    # if it is not there (or not working) build it again with the same settings as the notebook
    if X is None:
        tfidf = TfidfVectorizer(max_features=5000, min_df=3)
        tfidf_matrix = tfidf.fit_transform(clean)
        svd = TruncatedSVD(n_components=min(100, tfidf_matrix.shape[1] - 1), random_state=42)
        X = Normalizer().fit_transform(svd.fit_transform(tfidf_matrix))

    X = np.asarray(X, dtype=np.float32)
    labels = _df["cluster"].values
    ids = sorted(int(c) for c in set(labels))
    centroids = np.vstack([X[labels == c].mean(axis=0) for c in ids])
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    norms[norms == 0] = 1

    model_name = "Clustering model"
    if fitted is not None:
        model_name = MODEL_NAMES.get(type(fitted).__name__, type(fitted).__name__)
    return {"tfidf": tfidf, "svd": svd, "X": X, "tfidf_matrix": tfidf_matrix,
            "centroid_norm": centroids / norms, "cluster_ids": ids, "source": source,
            "model_name": model_name}


@st.cache_resource(show_spinner="Reading the clusters...")
def build_cluster_info(_df, _model, mtime):
    terms = np.array(_model["tfidf"].get_feature_names_out())
    info = {}
    for pos, c in enumerate(_model["cluster_ids"]):
        idx = np.where(_df["cluster"].values == c)[0]
        sub = _df.iloc[idx]

        mean_tfidf = np.asarray(_model["tfidf_matrix"][idx].mean(axis=0)).ravel()
        top_words = [str(w) for w in terms[mean_tfidf.argsort()[::-1][:10]]]

        genres = sub["listed_in"].str.split(",").explode().str.strip().value_counts().head(5)
        countries = sub["countries"].explode().dropna()
        countries = countries[countries != "Unknown"].value_counts().head(3)

        closeness = _model["X"][idx] @ _model["centroid_norm"][pos]
        rep_idx = idx[np.argsort(closeness)[::-1][:8]]

        info[c] = {
            "id": c,
            "name": f"Cluster {c} · " + " / ".join(genres.index[:2]),
            "size": int(len(idx)),
            "movie_pct": float((sub["type"] == "Movie").mean() * 100),
            "top_words": top_words,
            "genres": [(g, int(n)) for g, n in genres.items()],
            "countries": [(g, int(n)) for g, n in countries.items()],
            "top_rating": str(sub["rating"].value_counts().index[0]),
            "avg_year": float(sub["release_year"].mean()),
            "rep_idx": rep_idx,
        }
    return info


@st.cache_resource(show_spinner=False)
def get_pca(_X, mtime):
    """2D map of all the titles (the new input is placed on the same map)"""
    pca = PCA(n_components=2, random_state=42).fit(_X)
    return pca, pca.transform(_X)


def draw_map(coords, labels, titles, cluster_ids, names, highlight=None, star=None, similar=None):
    """cluster map: every dot is a title, the colour is its cluster, the star is the new input"""
    fig = go.Figure()
    all_idx = np.arange(len(coords))
    if len(all_idx) > 5000:
        all_idx = np.random.RandomState(1).choice(all_idx, 5000, replace=False)

    for pos, c in enumerate(cluster_ids):
        ids = all_idx[labels[all_idx] == c]
        dim = highlight is not None and c != highlight          # other clusters become light when we have a result
        fig.add_trace(go.Scatter(
            x=coords[ids, 0], y=coords[ids, 1], mode="markers", name=names[c],
            marker=dict(size=4 if dim else 6, color=PALETTE[pos % len(PALETTE)], opacity=0.12 if dim else 0.7),
            text=titles[ids], hovertemplate="%{text}<extra></extra>"))

    # cluster centres
    centres = np.array([coords[labels == c].mean(axis=0) for c in cluster_ids])
    fig.add_trace(go.Scatter(x=centres[:, 0], y=centres[:, 1], mode="text", text=[f"C{c}" for c in cluster_ids],
                             textfont=dict(size=15), showlegend=False, hoverinfo="skip"))

    if star is not None:
        for i in (similar if similar is not None else []):       # dotted lines to the closest titles
            fig.add_trace(go.Scatter(x=[star[0], coords[i, 0]], y=[star[1], coords[i, 1]], mode="lines",
                                     line=dict(width=1, dash="dot", color="#888888"),
                                     showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[star[0]], y=[star[1]], mode="markers+text", name="Your input",
                                 text=["Your input"], textposition="top center",
                                 marker=dict(symbol="star", size=28, color="#FFD700", line=dict(width=2, color="black"))))

    fig.update_layout(height=600, margin=dict(l=0, r=0, t=10, b=0), hovermode="closest",
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      legend=dict(title=dict(text="Clusters"), itemsizing="constant"))
    return fig


# ----------------------------------------------------------------------------
# Load everything
# ----------------------------------------------------------------------------
csv_path = find_file("netflix_with_clusters.csv")
if csv_path is None:
    st.error("netflix_with_clusters.csv was not found. Put it in the same folder as app.py.")
    st.stop()

mtime = csv_path.stat().st_mtime
df = load_data(str(csv_path), mtime)
if "cluster" not in df.columns:
    st.error("The csv has no 'cluster' column. Run the whole notebook and save the file again.")
    st.stop()

model = load_model(df, mtime)
info = build_cluster_info(df, model, mtime)
X = model["X"]
labels = df["cluster"].values
titles = df["title"].values
cluster_ids = model["cluster_ids"]
names = {c: info[c]["name"] for c in cluster_ids}
pca, coords = get_pca(X, mtime)

# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
st.title(" Netflix Clustering")
st.caption("Click a cluster to view it, or type your own input and press Cluster it.")

for key, default in [("user_text", ""), ("submitted", ""), ("focus", None)]:
    if key not in st.session_state:
        st.session_state[key] = default


def sample_text(ci):
    """a small sample input made from the top genres and words of the cluster"""
    return ", ".join(g for g, _ in ci["genres"][:2]) + ". " + " ".join(ci["top_words"][:8])


def pick_cluster(c):
    st.session_state["focus"] = c
    st.session_state["user_text"] = sample_text(info[c])
    st.session_state["submitted"] = ""


def cluster_doc(ci, res=None):
    """documentation of one cluster, shown beside the graph"""
    with st.container(border=True):
        st.markdown(f"### {md_safe(ci['name'])}")
        if res is not None:
            st.metric("Closeness of your input to the cluster centre", f"{res['closeness'] * 100:.0f}%")
        a, b = st.columns(2)
        a.metric("Titles", f"{ci['size']:,}")
        b.metric("Movies", f"{ci['movie_pct']:.0f}%")
        st.markdown("**Top words**")
        st.markdown(chips(ci["top_words"][:8]))
        st.markdown("**Top genres**")
        st.markdown(chips([f"{g} ({n})" for g, n in ci["genres"]]))
        st.markdown("**Top countries**")
        st.markdown(chips([f"{g} ({n})" for g, n in ci["countries"]]) or "Not clear")
        st.markdown(f"**Common rating:** {md_safe(ci['top_rating'])}  |  **Average release year:** {ci['avg_year']:.0f}")
        st.markdown("**Most typical titles**")
        for i in ci["rep_idx"][:4]:
            st.markdown(f"- {md_safe(df.iloc[int(i)]['title'])} ({df.iloc[int(i)]['type']}, {df.iloc[int(i)]['release_year']})")
        if res is not None:
            st.markdown("**Closest titles to your input**")
            for i in res["similar"]:
                st.markdown(f"- {md_safe(df.iloc[i]['title'])} ({df.iloc[i]['type']}, {df.iloc[i]['release_year']})")


# one button for every cluster (6 in a row)
per_row = 6
for start in range(0, len(cluster_ids), per_row):
    chunk = cluster_ids[start:start + per_row]
    cols = st.columns(per_row)
    for col, c in zip(cols, chunk):
        short = info[c]["name"].split(" · ", 1)[-1].split(" / ")[0]
        col.button(f"C{c} · {short[:14]}", on_click=pick_cluster, args=(c,), key=f"cluster_btn_{c}",
                   type="primary" if st.session_state["focus"] == c else "secondary")

# a form sends the text and the button click together, so Cluster it works with one click
with st.form("cluster_form"):
    user_text = st.text_area("Your input", key="user_text", height=90,
                             placeholder="Example: A young chef opens a small restaurant and falls in love...",
                             label_visibility="collapsed")
    go_clicked = st.form_submit_button("Cluster it 🎯", type="primary")
if go_clicked:
    st.session_state["submitted"] = user_text
    st.session_state["focus"] = None
    st.rerun()

submitted = st.session_state["submitted"].strip()

result = None
if submitted:
    content = make_content("Unknown", "Unknown", submitted, "Unknown", "Unknown", "Unknown", "Unknown")
    row = model["tfidf"].transform([clean_text(content)])
    if row.nnz == 0:
        st.warning("None of these words are known to the model. Try a longer or different description.")
    else:
        vec = Normalizer().fit_transform(model["svd"].transform(row)).astype(np.float32)
        centre_sims = model["centroid_norm"] @ vec[0]
        pos = int(np.argmax(centre_sims))
        sims = cosine_similarity(vec, X)[0]
        result = {"cluster": cluster_ids[pos], "closeness": float(centre_sims[pos]),
                  "star": pca.transform(vec)[0], "similar": [int(i) for i in np.argsort(sims)[::-1][:5]]}

active = result["cluster"] if result else st.session_state["focus"]

left, right = st.columns([2.7, 1.5])
with left:
    fig = draw_map(coords, labels, titles, cluster_ids, names, highlight=active,
                   star=result["star"] if result else None, similar=result["similar"] if result else None)
    try:
        st.plotly_chart(fig, width="stretch")
    except Exception:
        st.plotly_chart(fig, use_container_width=True)
with right:
    if active is not None:
        cluster_doc(info[active], result)
    else:
        st.info("Click a cluster above or type an input to see its documentation here.")
    st.markdown(f"**All {len(cluster_ids)} clusters**")
    with st.container(height=300):
        for c in cluster_ids:
            ci = info[c]
            st.markdown(f"**C{c} · {md_safe(ci['name'].split(' · ', 1)[-1])}** - {ci['size']:,} titles, {ci['movie_pct']:.0f}% movies")
            st.caption("Top words: " + md_safe(", ".join(ci["top_words"][:6])))
