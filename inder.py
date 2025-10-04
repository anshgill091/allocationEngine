# 📌 Internship Matching Prototype
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

# ----------------------------
# 🔧 Step 1: Define sample datasets
# ----------------------------

def load_sample_data():
    students = pd.DataFrame({
        "id": [1, 2, 3],
        "name": ["Amit", "Priya", "Rohit"],
        "skills": [
            "Python, Machine Learning, Data Science",
            "Marketing, Communication, Content Writing",
            "IoT, Hardware, Robotics"
        ]
    })

    internships = pd.DataFrame({
        "id": [101, 102, 103],
        "company": ["TechCorp", "AdSolutions", "SmartIoT"],
        "requirements": [
            "Data Analysis, Python, Machine Learning",
            "Marketing, SEO, Communication",
            "IoT, Smart Automation, Hardware"
        ]
    })

    return students, internships

# ----------------------------
# 🧪 Step 2: Vectorize text using TF-IDF
# ----------------------------

def vectorize_text(students, internships):
    combined_text = students["skills"].tolist() + internships["requirements"].tolist()
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(combined_text)

    student_vecs = tfidf_matrix[:len(students)]
    internship_vecs = tfidf_matrix[len(students):]

    return student_vecs, internship_vecs

# ----------------------------
# 🎯 Step 3: Match students to internships
# ----------------------------

def match_students_to_internships(students, internships, student_vecs, internship_vecs):
    similarity_matrix = cosine_similarity(student_vecs, internship_vecs)

    matches = []
    for i, student in students.iterrows():
        best_match_idx = similarity_matrix[i].argmax()
        matched_internship = internships.iloc[best_match_idx]
        matches.append({
            "student": student["name"],
            "company": matched_internship["company"],
            "requirements": matched_internship["requirements"],
            "score": round(similarity_matrix[i][best_match_idx], 2)
        })

    return matches

# ----------------------------
# 📤 Step 4: Display results
# ----------------------------

def display_matches(matches):
    print("\n🔍 Internship Matches:\n")
    for match in matches:
        print(f"🎯 {match['student']} → {match['company']} "
              f"(Match Score: {match['score']})\n   ↪ Requirements: {match['requirements']}\n")

# ----------------------------
# 🚀 Main Execution
# ----------------------------

if __name__ == "__main__":
    students, internships = load_sample_data()
    student_vecs, internship_vecs = vectorize_text(students, internships)
    matches = match_students_to_internships(students, internships, student_vecs, internship_vecs)
    display_matches(matches)