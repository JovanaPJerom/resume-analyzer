"""Resume Analyzer - backend (FastAPI).

It does two things:
  1. Predicts the job category of a resume with the model trained in Colab.
  2. Extracts skills with a dictionary (skills.json) and can compare them to a job description.

Run:  uvicorn main:app --reload --port 8080
Open: http://127.0.0.1:8080
"""
import io
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pdfplumber
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "resume_category_model.joblib"
SKILLS_PATH = BASE_DIR / "skills.json"
FRONTEND_DIR = BASE_DIR.parent / "frontend"

MAX_FILE_BYTES = 5 * 1024 * 1024   # 5 MB
MAX_TEXT_CHARS = 50000

app = FastAPI(title="Resume Analyzer")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ---------- Load the model and the skills dictionary once, at startup ----------
if not MODEL_PATH.exists():
    raise RuntimeError(
        f"Model file not found: {MODEL_PATH}\n"
        "Copy resume_category_model.joblib (downloaded from Colab) into the backend folder."
    )
model = joblib.load(MODEL_PATH)

SKILLS = json.loads(SKILLS_PATH.read_text(encoding="utf-8"))

# alias -> (skill, category)
alias_lookup = {}
for category, skills in SKILLS.items():
    for skill, aliases in skills.items():
        for alias in aliases:
            alias_lookup[alias.lower()] = (skill, category)

# One pattern that finds any alias as a whole word (so "java" does not match inside "javascript")
pattern = re.compile(
    r"(?<![A-Za-z0-9+#])("
    + "|".join(re.escape(a) for a in sorted(alias_lookup, key=len, reverse=True))
    + r")(?![A-Za-z0-9+#])",
    re.IGNORECASE,
)


# ---------- Helper functions ----------
def clean_text(text: str) -> str:
    """Same cleaning as in the Colab notebook (the model was trained on cleaned text)."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_skills(text: str) -> dict:
    found = {}
    for match in pattern.finditer(str(text)):
        skill, category = alias_lookup[match.group(1).lower()]
        found.setdefault(category, set()).add(skill)
    return {c: sorted(s) for c, s in found.items()}


def predict_categories(text: str, top_n: int = 3) -> list:
    """Return the top categories with a rough 'share' that adds up to 100% across the shown ones."""
    cleaned = clean_text(text)
    classes = [str(c) for c in model.classes_]

    if hasattr(model, "predict_proba"):          # e.g. Naive Bayes / Logistic Regression
        scores = model.predict_proba([cleaned])[0]
    else:                                        # e.g. Linear SVM
        scores = np.atleast_1d(model.decision_function([cleaned])[0])
        if len(classes) == 2 and scores.shape[0] == 1:   # binary case
            scores = np.array([-scores[0], scores[0]])

    top = np.argsort(scores)[::-1][:top_n]
    top_scores = scores[top]
    exp = np.exp(top_scores - top_scores.max())  # softmax over the shown categories
    shares = exp / exp.sum()
    return [{"name": classes[i], "share": round(float(s), 4)} for i, s in zip(top, shares)]


def flat(skills_by_category: dict) -> set:
    return {s for items in skills_by_category.values() for s in items}


def build_result(resume_text: str, job_description: str = "") -> dict:
    resume_text = resume_text.strip()[:MAX_TEXT_CHARS]
    if len(resume_text) < 20:
        raise HTTPException(status_code=400, detail="The resume text is too short or empty.")

    skills = extract_skills(resume_text)
    result = {
        "categories": predict_categories(resume_text),
        "skills": skills,
        "skill_count": len(flat(skills)),
        "characters_read": len(resume_text),
    }

    job_description = (job_description or "").strip()
    if job_description:
        job_skills = flat(extract_skills(job_description))
        resume_skills = flat(skills)
        matched = sorted(resume_skills & job_skills)
        missing = sorted(job_skills - resume_skills)
        result["match"] = {
            "score": round(100 * len(matched) / len(job_skills)) if job_skills else 0,
            "matched": matched,
            "missing": missing,
            "job_skills_found": len(job_skills),
        }
    return result


# ---------- API ----------
class TextRequest(BaseModel):
    text: str
    job_description: str = ""


@app.get("/health")
def health():
    return {"status": "ok", "categories": len(model.classes_), "skills_in_dictionary": len(alias_lookup)}


@app.post("/analyze")
def analyze(req: TextRequest):
    return build_result(req.text, req.job_description)


@app.post("/analyze-file")
async def analyze_file(file: UploadFile = File(...), job_description: str = Form("")):
    data = await file.read()
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(status_code=400, detail="File is too large (max 5 MB).")

    name = (file.filename or "").lower()
    if name.endswith(".pdf"):
        try:
            with pdfplumber.open(io.BytesIO(data)) as pdf:
                text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        except Exception:
            raise HTTPException(status_code=400, detail="Could not read this PDF.")
        if not text.strip():
            raise HTTPException(
                status_code=400,
                detail="No text found in the PDF. It may be a scanned image; paste the text instead.",
            )
    elif name.endswith(".txt"):
        text = data.decode("utf-8", errors="ignore")
    else:
        raise HTTPException(status_code=400, detail="Please upload a .pdf or .txt file.")

    return build_result(text, job_description)


# ---------- Serve the frontend ----------
@app.get("/")
def home():
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
