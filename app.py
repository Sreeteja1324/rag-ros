import streamlit as st
import pandas as pd
import time
from transformers import pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="RAG-ROS Resume Optimization System",
    layout="wide"
)

st.title("🔎 Retrieval-Augmented Generation Resume Optimization System (RAG-ROS)")
st.markdown("AI-powered Resume vs Job Description Matching using NLP + Zero-Shot Classification")

# --------------------------------------------------
# LOAD MODEL (CACHE FOR PERFORMANCE)
# --------------------------------------------------
@st.cache_resource
def load_model():
    return pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli"
    )

classifier = load_model()

# --------------------------------------------------
# SESSION STATE METRICS
# --------------------------------------------------
if "documents_processed" not in st.session_state:
    st.session_state.documents_processed = 0

if "total_processing_time" not in st.session_state:
    st.session_state.total_processing_time = 0

# --------------------------------------------------
# SIDEBAR METRICS
# --------------------------------------------------
st.sidebar.header("📊 Session Metrics")
st.sidebar.write(f"Documents Processed: {st.session_state.documents_processed}")

if st.session_state.documents_processed > 0:
    avg_time = (
        st.session_state.total_processing_time /
        st.session_state.documents_processed
    )
    st.sidebar.write(f"Average Processing Time: {round(avg_time, 2)} sec")

# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    resume_text = st.text_area("📄 Paste Resume Text", height=350)

with col2:
    job_description = st.text_area("📌 Paste Job Description", height=350)

# --------------------------------------------------
# SKILL LABELS
# --------------------------------------------------
default_skills = [
    "Python",
    "Machine Learning",
    "Deep Learning",
    "Natural Language Processing",
    "Data Analysis",
    "SQL",
    "Statistics",
    "Data Visualization",
    "Cloud Computing",
    "Big Data"
]

custom_skills_input = st.text_input(
    "➕ Add Custom Skills (comma-separated)"
)

if custom_skills_input:
    custom_skills = [s.strip() for s in custom_skills_input.split(",")]
    skill_labels = default_skills + custom_skills
else:
    skill_labels = default_skills

# --------------------------------------------------
# ANALYSIS BUTTON
# --------------------------------------------------
if st.button("🚀 Analyze Resume"):

    if resume_text and job_description:

        start_time = time.time()

        # -------------------------------
        # ZERO-SHOT CLASSIFICATION
        # -------------------------------
        classification_result = classifier(
            resume_text,
            candidate_labels=skill_labels
        )

        labels = classification_result["labels"]
        scores = classification_result["scores"]

        skill_data = list(zip(labels, scores))
        skill_data_sorted = sorted(
            skill_data,
            key=lambda x: x[1],
            reverse=True
        )

        # -------------------------------
        # TF-IDF + COSINE SIMILARITY
        # -------------------------------
        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform(
            [resume_text, job_description]
        )

        similarity_score = cosine_similarity(
            vectors[0],
            vectors[1]
        )[0][0]

        match_percentage = round(similarity_score * 100, 2)

        # -------------------------------
        # METRICS CALCULATION
        # -------------------------------
        top_skill_confidence = round(
            max(scores) * 100, 2
        )

        end_time = time.time()
        processing_time = round(
            end_time - start_time, 2
        )

        # Update session metrics
        st.session_state.documents_processed += 1
        st.session_state.total_processing_time += processing_time

        # -------------------------------
        # DISPLAY RESULTS
        # -------------------------------
        st.subheader("📊 Resume Analysis Results")

        m1, m2, m3, m4 = st.columns(4)

        m1.metric("Skill Match %", f"{match_percentage}%")
        m2.metric("Top Skill Confidence", f"{top_skill_confidence}%")
        m3.metric("Processing Time (sec)", processing_time)
        m4.metric("Documents Processed",
                  st.session_state.documents_processed)

        st.markdown("---")

        # -------------------------------
        # SKILL CONFIDENCE TABLE
        # -------------------------------
        st.subheader("🧠 Skill Confidence Breakdown")

        skill_df = pd.DataFrame(
            skill_data_sorted,
            columns=["Skill", "Confidence Score"]
        )

        skill_df["Confidence (%)"] = (
            skill_df["Confidence Score"] * 100
        )

        st.dataframe(
            skill_df[["Skill", "Confidence (%)"]],
            use_container_width=True
        )

        # -------------------------------
        # RESUME FIT INTERPRETATION
        # -------------------------------
        st.subheader("📌 Interpretation")

        if match_percentage >= 80:
            st.success("Excellent alignment with Job Description.")
        elif match_percentage >= 60:
            st.info("Moderate alignment. Resume can be optimized.")
        else:
            st.warning("Low alignment. Consider tailoring resume.")

        # -------------------------------
        # DOWNLOAD RESULTS
        # -------------------------------
        csv_data = skill_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="📥 Download Results as CSV",
            data=csv_data,
            file_name="rag_ros_resume_analysis.csv",
            mime="text/csv"
        )

    else:
        st.warning("⚠ Please enter both Resume and Job Description.")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("---")
st.markdown("Built using Python, Streamlit, HuggingFace Transformers, TF-IDF, and Cosine Similarity")