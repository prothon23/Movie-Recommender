"""
╔══════════════════════════════════════════════════════════════════════╗
║   CineMatch — Movie Recommendation System                           ║
║                                                                      ║
║   HOW TO USE:                                                        ║
║     1. Place your CSV file in the same folder as app.py             ║
║     2. Set CSV_FILE_PATH at line 40 to your CSV filename            ║
║     3. Set the correct column names in COLUMN_NAMES at line 52      ║
║     4. Run:  streamlit run app.py                                   ║
║                                                                      ║
║   Algorithm : Content-Based Filtering                               ║
║               TF-IDF Vectorization + Cosine Similarity             ║
╚══════════════════════════════════════════════════════════════════════╝
"""

# ─────────────────────────────────────────────────────────────────────
# SECTION 0 ── IMPORTS
# ─────────────────────────────────────────────────────────────────────
import os
import re
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


# ─────────────────────────────────────────────────────────────────────
# SECTION 1 ── CONFIGURATION  ← ★ THE ONLY SECTION YOU NEED TO EDIT ★
# ─────────────────────────────────────────────────────────────────────

CSV_FILE_PATH = r"C:\Movie-Recommendation\TMDB_IMDB_Movies_Dataset.csv"

COLUMN_NAMES = {
    "title":    "title",      # column that contains the movie title
    "genres":   "genres",     # column that contains the genres
    "overview": "overview",   # column that contains the plot summary
}

TOP_N = 5


# ─────────────────────────────────────────────────────────────────────
# SECTION 2 ── PAGE CONFIG  (must be the very first Streamlit call)
# ─────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get help":     None,
        "Report a bug": None,
        "About":        None,
    },
)


# ─────────────────────────────────────────────────────────────────────
# SECTION 3 ── GLOBAL CSS  — warm cinema / editorial aesthetic
#   Background : warm cream  #faf7f2
#   Text       : deep charcoal  #1e1e1e
#   Accent     : amber-gold  #c8922a
#   Fonts      : Cormorant Garamond (headings) + Source Sans 3 (body)
# ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,600;0,700;1,400&family=Source+Sans+3:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Source Sans 3', sans-serif;
    color: #1e1e1e;
}
.stApp { background: #faf7f2; }

[data-testid="stSidebar"] { background: #1c1a16 !important; border-right: 1px solid #2e2b24; }
[data-testid="stSidebar"] * { color: #d6cfbf !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #c8922a !important;
    font-family: 'Cormorant Garamond', serif !important;
    font-weight: 600 !important;
}

.hero-wrap { padding: 2.2rem 0 0.5rem; }
.hero-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: clamp(2.8rem, 6vw, 4.2rem);
    font-weight: 700; color: #1e1e1e;
    letter-spacing: -1px; line-height: 1.05; margin: 0;
}
.hero-title em { font-style: italic; color: #c8922a; }
.hero-sub { font-size: 1rem; color: #7a7060; font-weight: 300; margin-top: 0.5rem; }

.film-rule { display: flex; align-items: center; gap: 0.8rem; margin: 1.6rem 0 2rem; }
.film-rule-line { flex: 1; height: 1px; background: linear-gradient(90deg, #c8922a, #e8d5a8, transparent); }
.film-rule-dot { width: 6px; height: 6px; border-radius: 50%; background: #c8922a; flex-shrink: 0; }

.search-label {
    font-size: 0.72rem; font-weight: 600; letter-spacing: 2px;
    text-transform: uppercase; color: #9e9080; margin-bottom: 0.4rem; display: block;
}

div[data-testid="stTextInput"] input {
    background: #ffffff !important;
    border: 1.5px solid #ddd5c4 !important;
    border-radius: 8px !important;
    font-family: 'Source Sans 3', sans-serif !important;
    font-size: 1.05rem !important; color: #1e1e1e !important;
    padding: 0.7rem 1rem !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04) !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}
div[data-testid="stTextInput"] input:focus {
    border-color: #c8922a !important;
    box-shadow: 0 0 0 3px rgba(200,146,42,0.12) !important;
    outline: none !important;
}
div[data-testid="stTextInput"] input::placeholder { color: #b8ab98 !important; }

.stButton > button {
    background: #1e1e1e !important; color: #faf7f2 !important;
    border: none !important; border-radius: 8px !important;
    padding: 0.68rem 1.6rem !important;
    font-family: 'Source Sans 3', sans-serif !important;
    font-size: 0.92rem !important; font-weight: 600 !important;
    letter-spacing: 0.8px !important; text-transform: uppercase !important;
    box-shadow: 0 4px 16px rgba(30,30,30,0.18) !important;
    transition: background 0.2s, transform 0.15s !important;
    width: 100% !important;
}
.stButton > button:hover {
    background: #c8922a !important; transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(200,146,42,0.30) !important;
}

.sel-card {
    background: #ffffff; border-radius: 12px;
    padding: 1.2rem 1.5rem; margin-bottom: 1.4rem;
    border-left: 4px solid #c8922a;
    box-shadow: 0 2px 14px rgba(0,0,0,0.06);
}
.sel-movie-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: 1.5rem; font-weight: 700; color: #1e1e1e; margin-bottom: 0.3rem;
}
.sel-overview { font-size: 0.88rem; color: #6a6050; line-height: 1.55; margin-bottom: 0.5rem; }

.genre-pill {
    display: inline-block; background: #f3ede2; color: #7a5f20;
    border-radius: 20px; padding: 3px 12px; font-size: 0.72rem;
    font-weight: 600; margin: 0 4px 4px 0; letter-spacing: 0.3px;
}

.section-heading {
    font-family: 'Cormorant Garamond', serif;
    font-size: 1.2rem; font-weight: 600; color: #1e1e1e;
    letter-spacing: 0.5px; margin-bottom: 0.8rem;
    padding-bottom: 0.4rem; border-bottom: 1px solid #e8e0d2;
}

.rec-card {
    background: #ffffff; border-radius: 12px;
    padding: 1.1rem 1.4rem 1rem; margin-bottom: 0.9rem;
    border-left: 3px solid #e8d5a8;
    box-shadow: 0 2px 10px rgba(0,0,0,0.05);
    transition: border-color 0.2s, box-shadow 0.2s, transform 0.2s;
    position: relative;
}
.rec-card:hover {
    border-left-color: #c8922a;
    box-shadow: 0 6px 22px rgba(0,0,0,0.09);
    transform: translateY(-2px);
}
.rec-rank {
    position: absolute; top: 1rem; right: 1.2rem;
    font-family: 'Cormorant Garamond', serif;
    font-size: 2rem; font-weight: 700; color: #f0e8d8;
    line-height: 1; user-select: none;
}
.rec-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: 1.22rem; font-weight: 700; color: #1e1e1e;
    margin-bottom: 0.2rem; padding-right: 2.5rem;
}
.rec-overview { font-size: 0.83rem; color: #7a7060; line-height: 1.5; margin-bottom: 0.5rem; }
.rec-reason {
    font-size: 0.78rem; color: #c8922a; font-weight: 600;
    letter-spacing: 0.2px; margin-top: 0.3rem;
    padding-top: 0.5rem; border-top: 1px solid #f3ede2;
}

.sim-bar-bg { background: #f3ede2; border-radius: 4px; height: 4px; margin-top: 0.5rem; }
.sim-bar-fill { background: linear-gradient(90deg, #c8922a, #e8c86a); border-radius: 4px; height: 4px; }
.sim-label { font-size: 0.68rem; color: #b8a888; margin-top: 3px; }

.not-found-box {
    background: #fff9f0; border: 1px solid #f0d8a8; border-radius: 10px;
    padding: 1.2rem 1.5rem; color: #7a5820; font-size: 0.95rem; line-height: 1.6;
}
.not-found-box strong { color: #5a3a10; }

.placeholder-box {
    background: #ffffff; border-radius: 12px; padding: 3rem 2rem;
    text-align: center; color: #c4b8a4;
    box-shadow: 0 2px 10px rgba(0,0,0,0.04);
    font-family: 'Cormorant Garamond', serif;
    font-style: italic; font-size: 1.15rem;
}

.err-box {
    background: #fff5f5; border: 1px solid #ffd0d0; border-radius: 10px;
    padding: 1.2rem 1.5rem; color: #a03020; margin-bottom: 1rem;
}
.warn-box {
    background: #fffbf0; border: 1px solid #ffe08a; border-radius: 10px;
    padding: 1rem 1.4rem; color: #7a5800; font-size: 0.88rem;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────
# SECTION 4 ── HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────

def find_csv():
    """
    Search for the CSV file in two locations:
      1. Same directory as app.py  (recommended)
      2. Current working directory
    Returns the absolute path if found, None otherwise.
    """
    app_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(app_dir, CSV_FILE_PATH),
        os.path.join(os.getcwd(), CSV_FILE_PATH),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return os.path.abspath(p)
    return None


def clean_text(text):
    """
    Lowercase, remove punctuation, collapse whitespace.
    Used when building the 'tags' feature for TF-IDF.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_genres(genre_val):
    """
    Parse genres from common CSV formats:
      - 'Action|Adventure|Sci-Fi'  (pipe-separated)
      - 'Action, Adventure'        (comma-separated)
      - 'Action Adventure'         (space-separated)
    Returns a list of individual genre strings.
    """
    if not isinstance(genre_val, str) or not genre_val.strip():
        return []
    if "|" in genre_val:
        return [g.strip() for g in genre_val.split("|") if g.strip()]
    if "," in genre_val:
        return [g.strip() for g in genre_val.split(",") if g.strip()]
    return [g.strip() for g in genre_val.split() if g.strip()]


# ─────────────────────────────────────────────────────────────────────
# SECTION 5 ── DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_and_build_model(csv_path):
    """
    Load the CSV, preprocess it, and build the TF-IDF recommendation model.

    Preprocessing pipeline:
    ────────────────────────
    1. Read CSV and rename columns to internal names.
    2. Drop rows with missing titles; deduplicate by title.
    3. Parse genres into a Python list per row.
    4. Build a weighted 'tags' string per movie:
         genres   x3 (repeated to boost genre signal)
         overview x1 (natural language plot)
    5. Fit TF-IDF vectorizer on the tags column.
       → Returns a SPARSE matrix (memory-safe for large datasets).
         The full (n x n) similarity matrix is never stored because
         for 10,000+ movies it would require gigabytes of RAM.
    6. Build a lowercase-title → row-index lookup for fast search.

    Returns
    ───────
    df           : cleaned DataFrame (all original columns kept)
    tfidf_matrix : sparse TF-IDF matrix  (n_movies x n_features)
    movie_index  : pd.Series  lowercase_title → integer row index
    genre_map    : dict  lowercase_title → list[str] of genres
    """

    # ── 5-a: Load CSV ─────────────────────────────────────────────────
    df = pd.read_csv(csv_path, low_memory=False)

    # Rename user-configured columns to internal standard names
    rename = {}
    for internal_name, user_col_name in COLUMN_NAMES.items():
        if user_col_name in df.columns and user_col_name != internal_name:
            rename[user_col_name] = internal_name
    if rename:
        df = df.rename(columns=rename)

    # Normalize all column names to lowercase
    df.columns = df.columns.str.strip().str.lower()

    # ── 5-b: Validate required columns exist ──────────────────────────
    required = ["title", "genres", "overview"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"CSV is missing these columns: {missing_cols}. "
            f"Columns found: {df.columns.tolist()}. "
            f"Update COLUMN_NAMES in Section 1 of app.py."
        )

    # ── 5-c: Clean and deduplicate ─────────────────────────────────────
    df = df.dropna(subset=["title"]).copy()
    df["title"]    = df["title"].astype(str).str.strip()
    df["genres"]   = df["genres"].fillna("").astype(str)
    df["overview"] = df["overview"].fillna("").astype(str)
    df["poster_path"] = df["poster_path"].fillna("").astype(str)
    df = df[df["title"] != ""]
    df = df.drop_duplicates(subset="title", keep="first").reset_index(drop=True)

    # ── 5-d: Parse genres into list ───────────────────────────────────
    df["genres_list"] = df["genres"].apply(parse_genres)

    # ── 5-e: Build 'tags' feature ─────────────────────────────────────
    def build_tags(row):
        genre_tokens = " ".join(
            g.lower().replace(" ", "_").replace("-", "_")
            for g in row["genres_list"]
        )
        overview_clean = clean_text(row["overview"])
        return f"{genre_tokens} {genre_tokens} {genre_tokens} {overview_clean}"

    df["tags"] = df.apply(build_tags, axis=1)

    # ── 5-f: TF-IDF Vectorization → SPARSE matrix ─────────────────────
    tfidf = TfidfVectorizer(
        max_features=15000,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
    )
    tfidf_matrix = tfidf.fit_transform(df["tags"])

    # ── 5-g: Build lookup tables ───────────────────────────────────────
    # Lowercase keys so search is case-insensitive
    movie_index = pd.Series(
        df.index, index=df["title"].str.lower()
    ).drop_duplicates()

    genre_map = {
        row["title"].lower(): row["genres_list"]
        for _, row in df.iterrows()
    }

    return df, tfidf_matrix, movie_index, genre_map


# ─────────────────────────────────────────────────────────────────────
# SECTION 6 ── SEARCH FUNCTION
# ─────────────────────────────────────────────────────────────────────

def search_movies(query, df, max_results=6):
    """
    Partial-match search: find titles that contain the query string.
    Returns up to max_results matching title strings.
    Used to show live suggestions as the user types.
    """
    if not query or not query.strip():
        return []
    q = query.strip().lower()
    mask = df["title"].str.lower().str.contains(q, na=False, regex=False)
    return df[mask]["title"].tolist()[:max_results]


# ─────────────────────────────────────────────────────────────────────
# SECTION 7 ── RECOMMENDATION FUNCTION
# ─────────────────────────────────────────────────────────────────────

def get_recommendations(movie_title, df, tfidf_matrix, movie_index, genre_map, top_n=5):
    """
    Return top_n most content-similar movies for the given title.

    Memory-safe design:
    ────────────────────
    We do NOT pre-compute the full (n x n) similarity matrix.
    Instead, we compute similarity for ONE query movie on-demand
    using linear_kernel(query_vec, tfidf_matrix), which returns
    only a (1 x n) array — a few MB at most, regardless of dataset size.

    linear_kernel gives identical results to cosine_similarity
    because TfidfVectorizer already L2-normalizes its output
    (dot product of unit vectors = cosine similarity).

    Parameters
    ──────────
    movie_title  : str — title to find recommendations for
    df           : DataFrame from load_and_build_model
    tfidf_matrix : sparse matrix from load_and_build_model
    movie_index  : lowercase title → row index lookup
    genre_map    : lowercase title → genre list
    top_n        : number of recommendations to return

    Returns
    ───────
    List of dicts (title, overview, genres_list, similarity%, reason)
    Returns None if the title is not found.
    """
    key = movie_title.strip().lower()
    if key not in movie_index:
        return None

    idx = int(movie_index[key])

    # Compute similarity: this ONE row vs ALL rows
    # Result is a flat 1-D array of length n (number of movies)
    query_vec  = tfidf_matrix[idx]                                  # sparse (1 x features)
    sim_scores = linear_kernel(query_vec, tfidf_matrix).flatten()   # dense (n,)

    # Exclude the query movie itself
    sim_scores[idx] = -1.0

    # np.argpartition is much faster than full argsort for large arrays
    # It finds the top-n+1 positions without sorting everything
    top_indices = np.argpartition(sim_scores, -(top_n + 1))[-(top_n + 1):]
    top_indices = top_indices[np.argsort(sim_scores[top_indices])[::-1]][:top_n]

    src_genres = set(genre_map.get(key, []))

    results = []
    for movie_idx in top_indices:
        rec   = df.iloc[int(movie_idx)]
        score = float(sim_scores[int(movie_idx)])

        # Build human-readable match reason
        rec_genres = set(rec["genres_list"])
        shared     = src_genres & rec_genres
        if shared:
            reason = "Shares genre: " + ", ".join(sorted(shared)[:3])
        else:
            reason = "Similar themes and storytelling style"

        results.append({
            "title":       rec["title"],
            "overview":    str(rec["overview"]),
            "genres_list": rec["genres_list"],
            "similarity":  round(max(score, 0.0) * 100, 1),
            "reason":      reason,
        })

    return results


# ─────────────────────────────────────────────────────────────────────
# SECTION 8 ── LOAD DATA
# ─────────────────────────────────────────────────────────────────────

csv_path = find_csv()

# ── CSV not found → show setup instructions and stop ──────────────────
if csv_path is None:
    app_dir = os.path.dirname(os.path.abspath(__file__))
    st.markdown("""
<div style="font-family:'Cormorant Garamond',serif;font-size:2.8rem;
            font-weight:700;color:#1e1e1e;margin:2rem 0 0.5rem;">
   Movie<em style="color:#c8922a;font-style:italic;">Recommender</em>
</div>""", unsafe_allow_html=True)
    st.markdown(f"""
<div class="err-box">
<strong>CSV file not found: "{CSV_FILE_PATH}"</strong><br><br>
Place your CSV file in the same folder as <code>app.py</code> and
update <code>CSV_FILE_PATH</code> at <b>line 40</b> of the code.<br><br>
Expected location: <code>{os.path.join(app_dir, CSV_FILE_PATH)}</code>
</div>
""", unsafe_allow_html=True)
    st.markdown("""
<div class="warn-box">
<b>Your CSV must have these 3 columns (configure exact names at line 52):</b><br>
<code>title</code> &nbsp;—&nbsp; movie title &nbsp;|&nbsp;
<code>genres</code> &nbsp;—&nbsp; genre(s), e.g. Action|Drama &nbsp;|&nbsp;
<code>overview</code> &nbsp;—&nbsp; plot summary
</div>
""", unsafe_allow_html=True)
    st.stop()

# ── Load model (cached — runs once per session) ────────────────────────
try:
    with st.spinner("Loading dataset and building recommendation model…"):
        df, tfidf_matrix, movie_index, genre_map = load_and_build_model(csv_path)
except ValueError as e:
    st.markdown(f"""
<div class="err-box">
<strong>Column mapping error:</strong><br>{e}
</div>
""", unsafe_allow_html=True)
    st.stop()


# ─────────────────────────────────────────────────────────────────────
# SECTION 9 ── SIDEBAR
# ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## CineMatch")
    st.markdown("**Movie Recommendation System**")
    st.markdown("---")
    st.markdown(f"""
**Dataset**
- {len(df):,} movies loaded
- Source: `{os.path.basename(csv_path)}`
""")
    st.markdown("---")
    st.markdown("""
**How to use**

1. Type any movie name
2. Pick a title from suggestions
3. Click **Find Similar Movies**
4. Explore your 5 recommendations

---

**Algorithm**

Content-Based Filtering  
TF-IDF Vectorization  
*(genres x3 + overview)*  
On-demand Cosine Similarity

---

**Tech Stack**

Python · Streamlit  
scikit-learn · pandas · numpy

---
""")
    st.caption("College Mini Project")


# ─────────────────────────────────────────────────────────────────────
# SECTION 10 ── MAIN INTERFACE
# ─────────────────────────────────────────────────────────────────────

# ── Hero section ──────────────────────────────────────────────────────
st.markdown("""
<div class="hero-wrap">
  <div class="hero-title">Movie<em>Recommender</em></div>
  <div class="hero-sub">
      Discover movies you'll love &mdash; content-based recommendations
      powered by TF-IDF and cosine similarity
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="film-rule">
  <div class="film-rule-dot"></div>
  <div class="film-rule-line"></div>
  <div class="film-rule-dot"></div>
</div>
""", unsafe_allow_html=True)

# ── Search bar + Recommend button ─────────────────────────────────────
st.markdown('<span class="search-label">Search for a Movie</span>',
            unsafe_allow_html=True)

col_search, col_btn = st.columns([4, 1])

with col_search:
    search_query = st.text_input(
        label="search_input",
        label_visibility="collapsed",
        placeholder="e.g.  The Dark Knight,  Inception,  Interstellar…",
        key="search_query",
    )

with col_btn:
    st.markdown("<br>", unsafe_allow_html=True)
    recommend_clicked = st.button(
        "Find Similar Movies",
        use_container_width=True,
        key="recommend_btn",
    )

# ── Live suggestions (show as user types, before clicking Recommend) ──
if search_query and not recommend_clicked:
    suggestions = search_movies(search_query, df, max_results=6)
    if suggestions:
        # Show each suggestion as a clickable button
        for sug in suggestions:
            if st.button(f"  {sug}", key=f"sug__{sug}", use_container_width=True):
                # Store choice and refresh page
                st.session_state["chosen_title"] = sug
                st.rerun()

# ── Resolve which title to recommend ─────────────────────────────────
# Priority: suggestion click > first partial match of typed text
selected_title = None
if "chosen_title" in st.session_state:
    selected_title = st.session_state["chosen_title"]
elif search_query:
    matches = search_movies(search_query, df, max_results=1)
    if matches:
        selected_title = matches[0]

st.markdown("<br>", unsafe_allow_html=True)

# ── Recommendation results ────────────────────────────────────────────
if recommend_clicked:
    # Re-resolve title when button is clicked
    if search_query:
        matches = search_movies(search_query, df, max_results=1)
        if matches:
            selected_title = matches[0]

    if selected_title:
        # Show the selected movie card at the top
        sel_rows = df[df["title"].str.lower() == selected_title.lower()]
        if not sel_rows.empty:
            sel = sel_rows.iloc[0]
            genre_pills = "".join(
                f'<span class="genre-pill">{g}</span>'
                for g in sel["genres_list"]
            )
            overview_short = (
                sel["overview"][:200] + "…"
                if len(str(sel["overview"])) > 200
                else sel["overview"]
            )
            st.markdown(f"""
<div class="sel-card">
  <div style="font-size:0.7rem;font-weight:700;letter-spacing:2px;
              text-transform:uppercase;color:#c8922a;margin-bottom:0.3rem;">
    You searched for
  </div>
  <div class="sel-movie-title">{sel['title']}</div>
  <div style="margin-bottom:0.5rem;">{genre_pills}</div>
  <div class="sel-overview">{overview_short}</div>
</div>
""", unsafe_allow_html=True)

        # Fetch recommendations
        with st.spinner("Finding similar movies…"):
            recs = get_recommendations(
                selected_title, df, tfidf_matrix,
                movie_index, genre_map, TOP_N
            )

        if recs is None:
            st.markdown(f"""
<div class="not-found-box">
  <strong>"{selected_title}" was not found in the model.</strong><br>
  Try searching again with a different spelling.
</div>
""", unsafe_allow_html=True)

        elif len(recs) == 0:
            st.markdown("""
<div class="not-found-box">
  No similar movies found. Try a different title.
</div>
""", unsafe_allow_html=True)

        else:
            st.markdown(
                f'<div class="section-heading">'
                f'Because you liked <em>{selected_title}</em>, '
                f'you might enjoy&hellip;'
                f'</div>',
                unsafe_allow_html=True,
            )

            for rank, rec in enumerate(recs, 1):
                genre_pills = "".join(
                    f'<span class="genre-pill">{g}</span>'
                    for g in rec["genres_list"]
                )
                overview_short = (
                    rec["overview"][:160] + "…"
                    if len(rec["overview"]) > 160
                    else rec["overview"]
                )
                bar_width = max(4, min(100, rec["similarity"]))

                st.markdown(f"""
<div class="rec-card">
  <div class="rec-rank">{rank}</div>
  <div class="rec-title">{rec['title']}</div>
  <div style="margin-bottom:0.4rem;">{genre_pills}</div>
  <div class="rec-overview">{overview_short}</div>
  <div class="sim-bar-bg">
    <div class="sim-bar-fill" style="width:{bar_width}%"></div>
  </div>
  <div class="sim-label">Match score: {rec['similarity']}%</div>
  <div class="rec-reason">&#10140; {rec['reason']}</div>
</div>
""", unsafe_allow_html=True)

    else:
        # Button clicked but no movie resolved
        st.markdown(f"""
<div class="not-found-box">
  <strong>No movie found for "{search_query}".</strong><br>
  Try a partial title — for example type "dark" to find "The Dark Knight".<br>
  The dataset contains {len(df):,} movies.
</div>
""", unsafe_allow_html=True)

else:
    # Nothing clicked yet — show placeholder
    st.markdown("""
<div class="placeholder-box">
    Type a movie name above and click
    <strong>Find Similar Movies</strong> to discover your next watch.
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────
# SECTION 11 ── DATASET EXPLORER  (collapsible)
# ─────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
with st.expander("Browse the Dataset"):
    filter_q = st.text_input(
        "Filter by title, genre, or keyword in overview",
        placeholder="e.g.  space · comedy · romance",
        key="explorer_filter",
    )

    disp = df[["title", "genres", "overview"]].copy()
    disp.columns = ["Title", "Genres", "Overview"]

    if filter_q:
        fq = filter_q.lower()
        mask = (
            disp["Title"].str.lower().str.contains(fq, na=False)
            | disp["Genres"].str.lower().str.contains(fq, na=False)
            | disp["Overview"].str.lower().str.contains(fq, na=False)
        )
        disp = disp[mask]

    st.dataframe(disp.reset_index(drop=True), use_container_width=True, height=320)
    st.caption(f"Showing {len(disp):,} of {len(df):,} movies")