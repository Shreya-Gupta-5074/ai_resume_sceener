import os
import json
from typing import Union, List, Dict, Any
import fitz  # PyMuPDF
import pandas as pd
import streamlit as st
from pydantic import BaseModel, Field

# Try to import the google-genai SDK safely
try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


# ==========================================
# 1. Structured Output Schema (Pydantic)
# ==========================================
class ResumeEvaluation(BaseModel):
    score: int = Field(
        ...,
        description="A numeric score from 0 to 100 evaluating the complexity and depth of the candidate's projects.",
    )
    summary: str = Field(
        ...,
        description="An evaluation summary of the candidate's project complexity. This summary must consist of exactly three sentences.",
    )


# ==========================================
# 2. Text Extraction Function
# ==========================================
def extract_text_from_pdf(pdf_input: Union[str, bytes]) -> str:
    """Extracts all text content from a PDF file."""
    text_content = []
    doc = None
    try:
        if isinstance(pdf_input, str):
            if not os.path.exists(pdf_input):
                raise FileNotFoundError(f"The file path '{pdf_input}' does not exist.")
            doc = fitz.open(pdf_input)
        elif isinstance(pdf_input, bytes):
            doc = fitz.open(stream=pdf_input, filetype="pdf")
        else:
            raise TypeError("Input must be either a file path (str) or file bytes (bytes).")

        for page in doc:
            text_content.append(page.get_text())

    except Exception as e:
        st.error(f"Error extracting text from PDF: {e}")
        return ""
    finally:
        if doc is not None:
            doc.close()

    # Clean the text slightly to avoid token waste
    raw_text = "\n".join(text_content)
    return " ".join(raw_text.split())


# ==========================================
# 3. Gemini Analysis Function
# ==========================================
def analyze_resume_with_gemini(
    resume_text: str, job_description: str, active_api_key: str
) -> Dict[str, Any]:
    """Analyzes a resume against a job description using gemini-2.5-flash."""
    if not GENAI_AVAILABLE:
        st.error("The 'google-genai' library is not installed.")
        return {}

    try:
        # Pass the key dynamically so the sidebar input works
        client = genai.Client(api_key=active_api_key)

        system_instruction = (
            "You are an advanced technical recruiter. Your task is to analyze the candidate's "
            "resume and compare their technical projects against the requirements of the job description. "
            "Evaluate the complexity, scope, and engineering depth of their projects. You must "
            "strictly adhere to the output schema, providing a numeric score out of 100 and a "
            "summary text that is exactly three sentences long."
        )

        prompt = f"Job Description:\n{job_description}\n\nCandidate Resume:\n{resume_text}"

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                response_schema=ResumeEvaluation,
                temperature=0.1,
            ),
        )

        if response.parsed:
            return {
                "score": response.parsed.score,
                "summary": response.parsed.summary,
            }

        # Fallback if Pydantic parsing fails
        if response.text:
            data = json.loads(response.text)
            return {
                "score": int(data.get("score", 0)),
                "summary": str(data.get("summary", "")),
            }

        raise ValueError("Empty response received from the GenAI model.")

    except Exception as e:
        st.error(f"Error during Gemini analysis: {e}")
        return {}


# ==========================================
# 4. Ranking Function
# ==========================================
def rank_candidates(candidates: List[Dict[str, Any]]) -> pd.DataFrame:
    """Converts a list of candidate dictionaries into a sorted and ranked DataFrame."""
    df = pd.DataFrame(candidates)
    if df.empty:
        df["Rank"] = []
        return df

    df = df.sort_values(by="score", ascending=False).reset_index(drop=True)
    df["Rank"] = df.index + 1

    column_order = ["Rank"] + [col for col in df.columns if col != "Rank"]
    return df[column_order]


# ==========================================
# 5. Streamlit User Interface
# ==========================================
st.set_page_config(page_title="AI Resume Screener", layout="wide")

# Sidebar Configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    # Priority: 1. User Input, 2. Env Variable
    env_key = os.environ.get("GEMINI_API_KEY", "")
    user_api_key = st.text_input("Gemini API Key", value=env_key, type="password", help="Get a free key from aistudio.google.com")
    
    st.markdown("---")
    st.write("**Hackathon Details:**")
    st.write("Track: Data & AI Challenge")
    st.write("Model: `gemini-2.5-flash`")

st.title("🚀 AI Resume Screener")
st.write("Upload candidate resumes in PDF format and provide a job description to extract text, evaluate project complexity, and rank candidates automatically.")

# Inputs Section
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Job Requirements")
    job_description = st.text_area("Job Description", placeholder="Paste the target job description here...", height=200)

with col2:
    st.subheader("2. Candidate Data")
    uploaded_files = st.file_uploader("Upload Resumes (PDF)", type=["pdf"], accept_multiple_files=True)

# Screening Execution
st.markdown("---")
if st.button("Run AI Screening", type="primary"):
    if not job_description.strip():
        st.warning("⚠️ Please provide a job description.")
    elif not uploaded_files:
        st.warning("⚠️ Please upload at least one PDF resume.")
    elif not user_api_key:
        st.error("🚨 Cannot execute screening without a valid Gemini API Key. Please enter it in the sidebar.")
    else:
        candidates_results = []
        st.info("Starting AI Resume Screening...")
        
        progress_bar = st.progress(0)
        status_text = st.empty()

        for idx, file in enumerate(uploaded_files):
            status_text.text(f"[{idx+1}/{len(uploaded_files)}] Processing {file.name}...")
            
            pdf_bytes = file.read()
            extracted_text = extract_text_from_pdf(pdf_bytes)

            if not extracted_text.strip():
                st.warning(f"Could not extract readable text from {file.name}. Skipping.")
                continue

            analysis = analyze_resume_with_gemini(extracted_text, job_description, user_api_key)

            if analysis:
                candidates_results.append({
                    "Name": file.name,
                    "score": analysis.get("score", 0),
                    "summary": analysis.get("summary", "")
                })

            progress_bar.progress((idx + 1) / len(uploaded_files))

        status_text.text("Processing complete! ✅")
        
        if candidates_results:
            st.success("Screening successfully finished. See the leaderboard below.")
            ranked_df = rank_candidates(candidates_results)
            
            st.subheader("🏆 Official Leaderboard")
            st.dataframe(ranked_df, use_container_width=True, hide_index=True)
            
            # The Winning Feature: Download Button
            csv = ranked_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Leaderboard (CSV)",
                data=csv,
                file_name='ai_screening_results.csv',
                mime='text/csv',
            )
        else:
            st.error("No candidates were successfully analyzed.")