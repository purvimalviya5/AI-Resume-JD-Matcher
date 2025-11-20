import os
import joblib
import streamlit as st
import pdfplumber
import spacy
from sentence_transformers import SentenceTransformer, util
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
import random

nlp = spacy.load("en_core_web_sm")
embedder = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu",
    trust_remote_code=True
)

regressor_path = "models/xgb_fit_regressor.joblib"

if os.path.exists(regressor_path):
    regressor = joblib.load(regressor_path)
else:
    regressor = None

def extract_text_from_pdf(uploaded_file):
    text = ""
    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

def extract_skills(text):
    doc = nlp(text)
    skills = [ent.text for ent in doc.ents if ent.label_ in ["ORG", "PRODUCT", "SKILL"]]
    return list(set(skills))

def vectorize(text):
    return embedder.encode(text, convert_to_tensor=True)

def compute_similarity(resume_text, jd_text):
    res_vec = vectorize(resume_text)
    jd_vec = vectorize(jd_text)
    return float(util.cos_sim(res_vec, jd_vec)[0][0])

st.title("AI Resume–JD Matching System")
st.write("Upload a resume PDF and paste a job description to get a match score!")

resume_pdf = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
jd_text = st.text_area("Paste Job Description")

if st.button("Analyze"):
    if not resume_pdf:
        st.error("Please upload a PDF.")
        st.stop()
    if not jd_text.strip():
        st.error("Please paste a job description.")
        st.stop()

    resume_text = extract_text_from_pdf(resume_pdf)
    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(jd_text)
    similarity = compute_similarity(resume_text, jd_text)

    if regressor is not None:
        score = regressor.predict([[similarity]])[0]
    else:
        score = similarity * 100

    score = max(0, min(100, score))

    st.subheader("Resume–Job Description Match Results")
    st.metric(label="Match Score", value=f"{score:.1f}%")

    if score < 40:
        st.error("Low Match — Not recommended to apply. Improve your resume for this job.")
    elif score < 70:
        st.warning("Medium Match — You can apply, but improving relevant skills will help.")
    else:
        st.success("Strong Match — Great fit! You should apply.")

    # st.subheader("Quick Insights")
    # if score < 40:
    #     st.write("• Your resume has very few of the required skills.")
    #     st.write("• Try to learn Docker, Kubernetes, AWS, and MLOps basics.")
    # elif score < 70:
    #     st.write("• You match some of the job requirements.")
    #     st.write("• Learning CI/CD, cloud, and monitoring tools can improve your score.")
    # else:
    #     st.write("• Your skills match the job very well.")
    #     st.write("• Strong overlap in ML, cloud, and deployment skills.")

    def get_random_skills(jd_skills, n=2):
        if not jd_skills:
            return []
        return random.sample(jd_skills, min(n, len(jd_skills)))


    st.subheader("Quick Insights")

    random_skills = get_random_skills(jd_skills, 2)  # pick 2 random important skills

    if score < 40:
        st.write("• Your resume shows limited alignment with the job requirements.")
        if random_skills:
            st.write(f"• Consider learning or adding skills such as **{', '.join(random_skills)}**.")
        st.write("• Strengthening the core skills mentioned in the JD will improve your match.")

    elif score < 70:
        st.write("• Your resume matches some of the key job requirements.")
        if random_skills:
            st.write(f"• Gaining more experience in **{', '.join(random_skills)}** can increase your score.")
        st.write("• Updating your projects or experience to highlight relevant technologies is recommended.")

    else:
        st.write("• Your profile strongly aligns with the job description.")
        if random_skills:
            st.write(f"• Your resume reflects strong relevance to skills like **{', '.join(random_skills)}**.")
        st.write("• You have an excellent overall match for this position.")


    # Normalize skills to lowercase and remove spaces
    resume_skills = [skill.strip().lower() for skill in resume_skills]
    jd_skills = [skill.strip().lower() for skill in jd_skills]

    # Convert to sets
    resume_set = set(resume_skills)
    jd_set = set(jd_skills)

    matched_count = len(resume_set & jd_set)
    missing_count = len(jd_set - resume_set)


    fig, ax = plt.subplots()
    ax.bar(["Matched Skills", "Missing Skills"], [matched_count, missing_count], color=["#4CAF50", "#F44336"])
    ax.set_title("Skill Match Overview")
    ax.set_ylabel("Number of Skills")
    st.pyplot(fig)

    st.subheader("Suggestions to Improve Your Match")
    missing_skills = set(jd_skills) - set(resume_skills)
    if not missing_skills:
        st.write("You have all important skills for this job.")
    else:
        for skill in missing_skills:
            st.write(f"Add or learn {skill} (high impact)")

    st.subheader("Resume Skills")
    st.write(resume_skills)

    st.subheader("JD Skills")
    st.write(jd_skills)
