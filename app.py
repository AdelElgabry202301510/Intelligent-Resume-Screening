import os
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from utils.preprocessing import extract_text_from_file, clean_text
from utils.inference import load_roberta_classifier, predict_category
from utils.ranking import load_text_embedder, embed_texts, compute_cosine_similarity, build_job_query

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
MODEL_DIR = os.path.join(BASE_DIR, "models", "roberta_model")
if not os.path.isdir(MODEL_DIR):
    MODEL_DIR = None

HF_CLASSIFIER_MODEL_ID = os.environ.get("HF_CLASSIFIER_MODEL_ID") or "Adel-Elgabry/NLP-ResumeScreening"
HF_EMBEDDING_MODEL_ID = os.environ.get("HF_EMBEDDING_MODEL_ID") or "sentence-transformers/all-MiniLM-L6-v2"
HF_HUB_TOKEN = os.environ.get("HF_HUB_TOKEN")

ALLOWED_EXTENSIONS = {"pdf", "txt", "docx"}
MAX_RESUMES = 20

app = Flask(__name__)
app.secret_key = "change-this-secret"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

classifier_backend = None
embedder = None


def ensure_models_loaded():
    global classifier_backend, embedder
    if classifier_backend is None:
        classifier_backend = load_roberta_classifier(
            MODEL_DIR,
            hf_model_id=HF_CLASSIFIER_MODEL_ID,
            hf_api_token=HF_HUB_TOKEN,
        )
    if embedder is None:
        embedder = load_text_embedder(MODEL_DIR, hf_model_id=HF_EMBEDDING_MODEL_ID, hf_api_token=HF_HUB_TOKEN)


def cleanup_upload_folder():
    """Remove all files and subfolders from the uploads directory."""
    upload_dir = app.config["UPLOAD_FOLDER"]
    for entry in os.listdir(upload_dir):
        path = os.path.join(upload_dir, entry)
        try:
            if os.path.isfile(path) or os.path.islink(path):
                os.remove(path)
            elif os.path.isdir(path):
                import shutil
                shutil.rmtree(path)
        except Exception:
            pass


@app.teardown_appcontext
def cleanup_uploads_on_teardown(exception=None):
    """Empty the upload folder when the Flask application context terminates."""
    cleanup_upload_folder()


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def format_category(label):
    if isinstance(label, str) and label.startswith("LABEL_"):
        return label.replace("LABEL_", "Category ")
    return label.replace("_", " ").title()


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        job_title = request.form.get("job_title", "").strip()
        job_skills = request.form.get("job_skills", "").strip()
        job_description = request.form.get("job_description", "").strip()
        resume_files = request.files.getlist("resumes")

        if not job_title and not job_skills and not job_description:
            flash("Please enter a job title, skills, or description.", "danger")
            return redirect(request.url)

        if not resume_files or all(not file or file.filename == "" for file in resume_files):
            flash("Please upload at least one resume file.", "danger")
            return redirect(request.url)

        resume_candidates = []
        for resume_file in resume_files:
            if resume_file and allowed_file(resume_file.filename):
                filename = secure_filename(resume_file.filename)
                timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
                saved_name = f"{timestamp}_{filename}"
                saved_path = os.path.join(app.config["UPLOAD_FOLDER"], saved_name)
                resume_file.save(saved_path)
                text = extract_text_from_file(saved_path)
                text = clean_text(text)
                if text:
                    resume_candidates.append({
                        "name": filename,
                        "path": saved_path,
                        "text": text,
                    })

        if not resume_candidates:
            flash("No text could be extracted from the uploaded resume files.", "danger")
            return redirect(request.url)

        if len(resume_candidates) > MAX_RESUMES:
            resume_candidates = resume_candidates[:MAX_RESUMES]

        try:
            ensure_models_loaded()
        except RuntimeError as exc:
            flash(str(exc), "danger")
            return render_template("index.html")

        query_text = build_job_query(job_title, job_skills, job_description)
        query_embedding = embed_texts([query_text], embedder)[0]
        resume_texts = [candidate["text"] for candidate in resume_candidates]
        resume_embeddings = embed_texts(resume_texts, embedder)
        similarity_scores = compute_cosine_similarity(query_embedding, resume_embeddings)

        results = []
        for candidate, score in zip(resume_candidates, similarity_scores):
            category, confidence = predict_category(candidate["text"], classifier_backend)
            results.append({
                "candidate": candidate["name"],
                "category": format_category(category),
                "confidence": f"{confidence:.1f}%",
                "match": float(score * 100),
                "snippet": candidate["text"][:300].replace("\n", " "),
            })

        results.sort(key=lambda row: row["match"], reverse=True)
        top_k = min(10, len(results))

        return render_template(
            "results.html",
            job_title=job_title,
            job_skills=job_skills,
            job_description=job_description,
            results=results,
            top_k=top_k,
        )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
