import math

# =============================================================
# Redrob AI Campus Hackathon — Resume Matching Engine
# Build: TF-IDF + Cosine Similarity (no external libraries)
# =============================================================


# ─────────────────────────────────────────────────────────────
# SKILL_ALIASES  (used exactly as provided — not modified)
# ─────────────────────────────────────────────────────────────
SKILL_ALIASES = {
    # Languages
    "python":       "python",
    "pyhton":       "python",
    "java":         "java",
    "javascript":   "javascript",
    "javascrpit":   "javascript",
    "js":           "javascript",
    "typescript":   "typescript",
    "typescrpit":   "typescript",
    "c++":          "cpp",
    "cpp":          "cpp",
    "r":            "r",
    "kotlin":       "kotlin",
    # ML / Data
    "machinelearning":     "machine_learning",
    "machine learning":    "machine_learning",
    "ml":                  "machine_learning",
    "sklearn":             "machine_learning",
    "deeplearning":        "deep_learning",
    "deep learning":       "deep_learning",
    "deep-learning":       "deep_learning",
    "tensorflow":          "tensorflow",
    "pytorch":             "pytorch",
    "keras":               "keras",
    "nlp":                 "nlp",
    "bert":                "bert",
    "xgboost":             "xgboost",
    "feature engineering": "feature_engineering",
    "statistics":          "statistics",
    "stats":               "statistics",
    "regression":          "regression",
    "clustering":          "clustering",
    "data-viz":            "data_visualization",
    "data visualization":  "data_visualization",
    "data viz":            "data_visualization",
    "matplotlib":          "data_visualization",
    "tableau":             "data_visualization",
    "power-bi":            "data_visualization",
    "power bi":            "data_visualization",
    "powerbi":             "data_visualization",
    "pandas":              "pandas",
    "numpy":               "numpy",
    # Web — Frontend
    "react":    "react",
    "reacts":   "react",
    "reactjs":  "react",
    "vue":      "vue",
    "vue.js":   "vue",
    "vuejs":    "vue",
    "redux":    "redux",
    "tailwind": "tailwind",
    "html/css": "html_css",
    "html css": "html_css",
    "html":     "html_css",
    "css":      "html_css",
    "jest":     "jest",
    "graphql":  "graphql",
    # Web — Backend
    "node.js":       "nodejs",
    "nodejs":        "nodejs",
    "node js":       "nodejs",
    "flask":         "flask",
    "spring boot":   "spring_boot",
    "springboot":    "spring_boot",
    "rest api":      "rest_api",
    "rest":          "rest_api",
    "restapi":       "rest_api",
    "microservices": "microservices",
    # Databases
    "sql":        "sql",
    "mysql":      "mysql",
    "mysq":       "mysql",
    "postgresql": "postgresql",
    "postgres":   "postgresql",
    "mongodb":    "mongodb",
    "redis":      "redis",
    # DevOps / Cloud
    "docker":     "docker",
    "kubernetes": "kubernetes",
    "kubernates": "kubernetes",
    "k8s":        "kubernetes",
    "ci/cd":      "ci_cd",
    "cicd":       "ci_cd",
    "ci cd":      "ci_cd",
    "aws":        "aws",
    # Mobile
    "android":  "android",
    "firebase": "firebase",
    # CS Fundamentals
    "algorithms":             "algorithms",
    "algoritms":              "algorithms",
    "data structure":         "data_structures",
    "data structures":        "data_structures",
    "competitive programming":"competitive_programming",
    # Design
    "ui/ux": "ui_ux",
    "ui ux": "ui_ux",
    "figma": "figma",
}


# ─────────────────────────────────────────────────────────────
# DATASET — 10 Resumes
# ─────────────────────────────────────────────────────────────
RESUMES = [
    {"id": "01", "name": "Arjun Sharma",    "raw": "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"},
    {"id": "02", "name": "Priya Nair",      "raw": "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"},
    {"id": "03", "name": "Rahul Gupta",     "raw": "Java, Spring Boot, MySql, Microservices, Docker, kubernetes"},
    {"id": "04", "name": "Sneha Patel",     "raw": "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"},
    {"id": "05", "name": "Vikram Singh",    "raw": "C++, Algoritms, Data Structure, competitive programming, python"},
    {"id": "06", "name": "Ananya Krishnan", "raw": "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"},
    {"id": "07", "name": "Karan Mehta",     "raw": "Python, Sklearn, XGboost, feature engineering, SQL, tableau"},
    {"id": "08", "name": "Deepika Rao",     "raw": "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"},
    {"id": "09", "name": "Aditya Kumar",    "raw": "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"},
    {"id": "10", "name": "Meera Iyer",      "raw": "python, R, statistics, ML, regression, clustering, Power-BI"},
]

# ─────────────────────────────────────────────────────────────
# DATASET — 3 Job Descriptions
# ─────────────────────────────────────────────────────────────
JOB_DESCRIPTIONS = [
    {
        "id": "JD-1", "company": "Kakao", "role": "ML Engineer",
        "skills_raw": "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization, NLP, BERT, Feature Engineering, Statistics",
    },
    {
        "id": "JD-2", "company": "Naver", "role": "Backend Engineer",
        "skills_raw": "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes, REST API, CI/CD, Redis",
    },
    {
        "id": "JD-3", "company": "Line", "role": "Frontend Engineer",
        "skills_raw": "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS, Node.js, GraphQL, Redux, Jest, AWS",
    },
]


# ─────────────────────────────────────────────────────────────
# STEP 1 & 2 — Normalize + Deduplicate skills
# ─────────────────────────────────────────────────────────────
def normalize_skills(raw_string):
    """
    1. Split on commas, lowercase, strip whitespace.
    2. Match multi-word phrases first (longest-first greedy).
    3. Fall back to single-token alias lookup.
    4. Discard tokens not in SKILL_ALIASES.
    5. Deduplicate, preserving first-occurrence order.
    """
    tokens = [t.strip().lower() for t in raw_string.split(",")]

    multi_word_keys = sorted(
        [k for k in SKILL_ALIASES if " " in k],
        key=len, reverse=True
    )

    canonical = []
    seen = set()

    for token in tokens:
        matched = False
        for phrase in multi_word_keys:
            if token == phrase:
                canon = SKILL_ALIASES[phrase]
                if canon not in seen:
                    canonical.append(canon)
                    seen.add(canon)
                matched = True
                break
        if not matched and token in SKILL_ALIASES:
            canon = SKILL_ALIASES[token]
            if canon not in seen:
                canonical.append(canon)
                seen.add(canon)

    return canonical


# ─────────────────────────────────────────────────────────────
# STEP 3 — Build shared vocabulary (resume skills only)
# ─────────────────────────────────────────────────────────────
def build_vocabulary(normalized_resumes):
    vocab = set()
    for skills in normalized_resumes:
        vocab.update(skills)
    return sorted(vocab)  # alphabetical


# ─────────────────────────────────────────────────────────────
# STEP 4 — TF-IDF vectors for resumes
# ─────────────────────────────────────────────────────────────
def compute_tfidf(normalized_resumes, vocab):
    N = len(normalized_resumes)  # 10

    # df: number of resumes containing each skill
    df = {skill: 0 for skill in vocab}
    for skills in normalized_resumes:
        for skill in set(skills):
            if skill in df:
                df[skill] += 1

    # IDF = ln(N / df)  —  natural log, no smoothing
    idf = {skill: math.log(N / df[skill]) for skill in vocab if df[skill] > 0}

    # TF-IDF: after dedup TF = 1/n  (n = unique skill count per resume)
    vectors = []
    for skills in normalized_resumes:
        n = len(skills)
        vec = []
        for skill in vocab:
            if skill in skills:
                tf = 1.0 / n
                vec.append(tf * idf.get(skill, 0.0))
            else:
                vec.append(0.0)
        vectors.append(vec)

    return vectors, idf


# ─────────────────────────────────────────────────────────────
# STEP 5 — Binary vectors for JDs
# ─────────────────────────────────────────────────────────────
def build_jd_vector(jd_skills_raw, vocab):
    skill_set = set(normalize_skills(jd_skills_raw))
    return [1.0 if skill in skill_set else 0.0 for skill in vocab]


# ─────────────────────────────────────────────────────────────
# STEP 6 — Cosine Similarity
# ─────────────────────────────────────────────────────────────
def cosine_similarity(a, b):
    dot    = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    normalized    = [normalize_skills(r["raw"]) for r in RESUMES]
    vocab         = build_vocabulary(normalized)
    tfidf_vectors, _ = compute_tfidf(normalized, vocab)

    for jd in JOB_DESCRIPTIONS:
        jd_vec = build_jd_vector(jd["skills_raw"], vocab)

        scores = []
        for i, r in enumerate(RESUMES):
            sim = cosine_similarity(tfidf_vectors[i], jd_vec)
            scores.append((r["name"], round(sim, 2)))

        scores.sort(key=lambda x: (-x[1], x[0]))
        top3 = ", ".join(f"{name}({score:.2f})" for name, score in scores[:3])
        print(f"{jd['id']} — {jd['company']} ({jd['role']})")
        print(f"{top3}\n")


if __name__ == "__main__":
    main()