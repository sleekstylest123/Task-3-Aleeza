# ============================================================
#   PROJECT 3 — Tech Stack Recommender
#   DecodeLabs | Batch 2026
#   Algorithm: Content-Based Filtering (TF-IDF + Cosine Similarity)
# ============================================================

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────
# STEP 1: INGESTION — Load Dataset
# ─────────────────────────────────────────
def load_dataset(filepath):
    """Load the job roles and their skills from CSV."""
    df = pd.read_csv(filepath)
    print(f"\n✅ Dataset loaded: {len(df)} job roles found.\n")
    return df


# ─────────────────────────────────────────
# STEP 2: VECTOR MAPPING — TF-IDF
# ─────────────────────────────────────────
def build_tfidf_matrix(df):
    """
    Convert all job role skill strings into TF-IDF weighted vectors.
    
    TF  = how often a skill appears in a role's skill list
    IDF = penalizes common skills, rewards rare/specific ones
    Result: each job role becomes a numerical vector in shared skill space.
    """
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(df['skills'])
    print("✅ TF-IDF matrix built.")
    print(f"   Shape: {tfidf_matrix.shape[0]} roles × {tfidf_matrix.shape[1]} unique skills\n")
    return vectorizer, tfidf_matrix


# ─────────────────────────────────────────
# STEP 3: SCORING — Cosine Similarity
# ─────────────────────────────────────────
def get_recommendations(user_skills, df, vectorizer, tfidf_matrix, top_n=3):
    """
    Core recommendation engine.
    
    - Converts user skills into the same TF-IDF vector space
    - Calculates cosine similarity against every job role
    - Sorts by score (descending) and returns Top-N matches
    
    Cosine Similarity Score:
        1.0 = Perfect match (identical direction)
        0.5 = Partial match
        0.0 = No overlap at all
    """
    # Warn user about skills not found in the dataset vocabulary
    known_vocab = vectorizer.get_feature_names_out()
    unknown = [s for s in user_skills if s.lower() not in known_vocab]
    if unknown:
        print(f"  ⚠️  These skills were not found in dataset: {', '.join(unknown)}")
        print(f"  ℹ️  They will be ignored in matching.\n")

    # Convert user input into a single string
    user_input_str = ' '.join(user_skills)

    # Transform user input using the SAME vectorizer (same vocabulary)
    user_vector = vectorizer.transform([user_input_str])

    # Calculate cosine similarity between user vector and all job role vectors
    similarity_scores = cosine_similarity(user_vector, tfidf_matrix).flatten()

    # Attach scores to job roles
    df = df.copy()
    df['similarity_score'] = similarity_scores

    # STEP 4: SORTING — descending order
    df_sorted = df.sort_values('similarity_score', ascending=False)

    # STEP 5: FILTERING — Top-N only (prevent choice overload)
    # Also guard against all-zero scores (complete vocabulary mismatch)
    top_recommendations = df_sorted.head(top_n)

    if top_recommendations['similarity_score'].sum() == 0:
        print("  ❌ No matches found. None of your skills matched the dataset.")
        print("  💡 Try skills like: Python, SQL, Docker, React, AWS, Java\n")
        return None

    return top_recommendations


# ─────────────────────────────────────────
# DISPLAY — Formatted Output
# ─────────────────────────────────────────
def display_recommendations(recommendations, user_skills):
    print("=" * 55)
    print("        🤖 TECH STACK RECOMMENDER — DecodeLabs")
    print("=" * 55)
    print(f"\n👤 Your Skills: {', '.join(user_skills)}\n")
    print("🏆 Top Job Role Recommendations:\n")
    print("-" * 55)

    for rank, (_, row) in enumerate(recommendations.iterrows(), start=1):
        score_percent = round(row['similarity_score'] * 100, 2)
        bar = "█" * int(score_percent / 5)  # visual bar
        print(f"  #{rank}  {row['job_role']}")
        print(f"       Match Score : {score_percent}%")
        print(f"       [{bar}]")
        print(f"       Skills Needed: {row['skills'].replace('_', ' ')}")
        print()

    print("=" * 55)
    print("  💡 Tip: Add more skills to refine your results!")
    print("=" * 55)


# ─────────────────────────────────────────
# COLD START GUARD — Minimum 3 Skills
# ─────────────────────────────────────────
def get_user_input():
    """
    Handles the Cold Start Problem.
    Forces at least 3 skill inputs to ensure
    the user vector is non-zero and meaningful.
    """
    print("\n" + "=" * 55)
    print("   🚀 Welcome to the Tech Stack Recommender!")
    print("=" * 55)
    print("\nEnter your skills one by one.")
    print("(Minimum 3 required for accurate recommendations)\n")

    skills = []
    while len(skills) < 3:
        skill = input(f"  Skill #{len(skills)+1}: ").strip().replace(" ", "_")
        if skill:
            skills.append(skill)
        else:
            print("  ⚠️  Please enter a valid skill.")

    # Allow more skills (optional)
    print("\n  You can add more skills (press Enter to skip):")
    while True:
        skill = input(f"  Skill #{len(skills)+1} (optional): ").strip().replace(" ", "_")
        if not skill:
            break
        skills.append(skill)

    return skills


# ─────────────────────────────────────────
# MAIN — Run the Pipeline
# ─────────────────────────────────────────
if __name__ == "__main__":

    # Load dataset
    df = load_dataset("raw_skills.csv")

    # Build TF-IDF vectors for all job roles
    vectorizer, tfidf_matrix = build_tfidf_matrix(df)

    # Get user skills (Cold Start protected — min 3)
    user_skills = get_user_input()

    # Run recommendation pipeline
    recommendations = get_recommendations(
        user_skills, df, vectorizer, tfidf_matrix, top_n=3
    )

    # Display results
    if recommendations is not None:
        display_recommendations(recommendations, user_skills)
