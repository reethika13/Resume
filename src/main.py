from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import string
import os

# =========================
# READ RESUME
# =========================
with open("data/resume.txt", "r", encoding="utf-8") as f:
    resume_text = f.read()

# =========================
# JOB TITLES & FILE PATHS
# =========================
jobs = {
    "AI Engineer": "data/job1.txt",
    "ML Engineer": "data/job2.txt",
    "Data Scientist": "data/job3.txt"
}

# =========================
# BASIC STOPWORDS
# =========================
stopwords = {
    "i", "am", "a", "the", "and", "in", "of",
    "we", "are", "for", "to", "with", "is"
}

# =========================
# SKILL NORMALIZATION
# =========================
skill_mapping = {
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "sklearn": "scikit learn",
    "scikitlearn": "scikit learn"
}

# =========================
# TECHNICAL SKILL VOCABULARY
# =========================
skill_keywords = {
    "python", "machine learning", "artificial intelligence",
    "scikit learn", "pandas", "numpy", "sql",
    "data analysis", "data preprocessing", "eda",
    "feature engineering", "model evaluation",
    "deep learning", "nlp",
    "data structures", "algorithms",
    "java", "c++", "git", "firebase"
}

# =========================
# PREPROCESS FUNCTION
# =========================
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = [w for w in text.split() if w not in stopwords]
    clean_text = " ".join(words)

    for short, full in skill_mapping.items():
        clean_text = clean_text.replace(short, full)

    return clean_text

# =========================
# PREPROCESS RESUME
# =========================
resume_clean = preprocess(resume_text)

# =========================
# PREPROCESS JOBS
# =========================
job_titles = []
job_texts = []

for title, path in jobs.items():
    if not os.path.exists(path):
        continue

    with open(path, "r", encoding="utf-8") as f:
        job_clean = preprocess(f.read())
        job_titles.append(title)
        job_texts.append(job_clean)

# =========================
# TF-IDF
# =========================
vectorizer = TfidfVectorizer(ngram_range=(1, 2))
tfidf_matrix = vectorizer.fit_transform([resume_clean] + job_texts)

feature_names = vectorizer.get_feature_names_out()
resume_vector = tfidf_matrix[0].toarray()[0]

# =========================
# SCORING + ANALYSIS
# =========================
results = []

for i, title in enumerate(job_titles):
    job_vector = tfidf_matrix[i + 1].toarray()[0]

    # Raw cosine similarity
    raw_score = cosine_similarity(
        tfidf_matrix[0:1],
        tfidf_matrix[i + 1:i + 2]
    )[0][0]

    # Fresher-friendly normalization
    score = (raw_score * 60) + 20
    if score > 85:
        score = 85
    score = round(score, 2)

    # Match level
    if score < 20:
        level = "Low Match"
    elif score < 40:
        level = "Moderate Match"
    elif score < 60:
        level = "Good Match"
    else:
        level = "Strong Match"

    # =========================
    # MATCHED & MISSING SKILLS
    # =========================
    matched = []
    missing = []

    for idx, word in enumerate(feature_names):
        if word not in skill_keywords:
            continue

        if resume_vector[idx] > 0 and job_vector[idx] > 0:
            matched.append(word)
        elif resume_vector[idx] == 0 and job_vector[idx] > 0:
            missing.append(word)

    matched = matched[:5]
    missing = missing[:5]

    results.append((title, score, level, matched, missing))

# ==========================
# SORT RESULTS (BEST → WORST)
# =========================
results.sort(key=lambda x: x[1], reverse=True)

# =========================
# PRINT OUTPUT
# =========================
print("\n========== RESUME MATCH RESULTS ==========\n")

for idx, (title, score, level, matched, missing) in enumerate(results, start=1):
    print(f"{idx}. {title} : {score}% ({level})")

    if matched:
        print(f"   Matched skills : {', '.join(matched)}")
    else:
        print("   Matched skills : None")

    if missing:
        print(f"   Missing skills : {', '.join(missing)}")
    else:
        print("   Missing skills : None (core requirements covered)")

    print()

print(f"Best suited role for this resume: {results[0][0]}")
print("\n=========================================\n")
