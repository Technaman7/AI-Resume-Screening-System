import streamlit as st
from parser import extract_text
from preprocess import clean_text
from vectorizer import get_tfidf
from similarity import get_similarity

st.title("Resume Screening System")

resume_file = st.file_uploader("Upload Resume")
jd = st.text_area("Paste Job Description")

if st.button("Analyze"):
    resume_text = extract_text(resume_file)
    jd_text = jd

    resume_clean = clean_text(resume_text)
    jd_clean = clean_text(jd_text)

    tfidf_matrix = get_tfidf([resume_clean, jd_clean])
    score = get_similarity(tfidf_matrix)

    st.write(f"Match Score: {score:.2f}%")