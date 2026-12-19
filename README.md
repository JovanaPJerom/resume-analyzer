# Resume Analyzer (Web App)

A small web app around the model you trained in Colab. Paste a resume or upload a PDF and it:

1. predicts the **likely job category** (using your trained model),
2. extracts **skills and technology keywords** (using `skills.json`),
3. optionally compares the resume with a **job description** and shows matched and missing skills.

- **Backend:** FastAPI (Python)
- **Frontend:** one HTML page, served by the same backend, so you run only one command.

```
resume-analyzer-app/
├── backend/
│   ├── main.py                        # the API
│   ├── skills.json                    # skills dictionary (included, you can edit it)
│   ├── requirements.txt
│   └── resume_category_model.joblib   # <- YOU add this file (from Colab)
└── frontend/
    └── index.html                     # the web page
```

## Setup in VS Code (Windows)

1. Open the `resume-analyzer-app` folder in VS Code (File > Open Folder).
2. Copy `resume_category_model.joblib` (downloaded from Colab) into the `backend` folder.
3. Open a terminal (Terminal > New Terminal) and run:

```powershell
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8080
```

4. Open **http://127.0.0.1:8080** in your browser.

Mac / Linux: use `source venv/bin/activate` instead of `venv\Scripts\activate`.

### Starting again later

You only need to repeat these (the packages are already installed):

```powershell
cd backend
venv\Scripts\activate
uvicorn main:app --reload --port 8080
```

## Common problems

| Problem | Fix |
|---|---|
| `running scripts is disabled` when activating | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again. |
| `[WinError 10013]` socket error | Port is blocked or busy. Use another port, for example `--port 8081`. |
| `Model file not found` | Put `resume_category_model.joblib` inside `backend` (check the name has no `(1)` or double extension). |
| Version warning or error loading the model | Install the same scikit-learn version as Colab: `pip install scikit-learn==<version>` (get it with `!pip show scikit-learn` in Colab). |
| PDF says "No text found" | The PDF is a scanned image. Use "Paste text" instead. |
| `uvicorn` not recognized | The environment is not active. Run `venv\Scripts\activate` first. |

## Using the API directly

```bash
curl -X POST http://127.0.0.1:8080/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "Python, SQL, Pandas, Docker, AWS. Built machine learning models.", "job_description": "Needs Python, SQL and Tableau"}'
```

```bash
curl -X POST http://127.0.0.1:8080/analyze-file -F "file=@resume.pdf" -F "job_description=Needs Python and SQL"
```

Interactive docs: **http://127.0.0.1:8080/docs**

## Adding more skills

Open `backend/skills.json` and add an entry. Format: `"skill name": ["alias 1", "alias 2"]` under a category. Restart the server (it restarts by itself in `--reload` mode when you save `main.py`, but you must restart after editing only `skills.json`).

## How it works (for your report)

1. At startup the server loads the model and the skills dictionary once.
2. The page sends the resume text (or file) to `/analyze` or `/analyze-file`.
3. For a PDF, `pdfplumber` extracts the text.
4. The text is cleaned the same way as in training, and the model (TF-IDF + classifier) ranks the job categories.
5. Skills are found by whole-word matching against the dictionary (so "java" does not match inside "javascript").
6. If a job description is given, the skills found in each are compared to give a match score.

**Limits:** the category model only knows the categories in your training dataset. Skill extraction only finds skills that are in `skills.json`. Scanned PDFs are not supported.
