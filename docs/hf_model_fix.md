Model repo check and quick fixes
=================================

Summary
-------
The hosted model `Adel-Elgabry/NLP-ResumeScreening` currently reports no supported pipelines (pipeline_tag is null). The repo contains these files:

```
.gitattributes
config.json
model.safetensors
tokenizer.json
tokenizer_config.json
```

This means the repo has weights and tokenizer files but does not declare that it is a classification pipeline for the HF Inference API.

Two safe fixes
--------------

1) Easiest (recommended if you have the original fine-tuned model locally): re-upload using the Transformers push helpers which will set the correct metadata.

Example (run where your local model folder exists):

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# load your local fine-tuned model (or from a checkpoint)
model = AutoModelForSequenceClassification.from_pretrained("/path/to/local/model")
tokenizer = AutoTokenizer.from_pretrained("/path/to/local/model")

# this will push model, tokenizer and metadata (including pipeline tag)
model.push_to_hub("Adel-Elgabry/NLP-ResumeScreening", use_auth_token=True)
tokenizer.push_to_hub("Adel-Elgabry/NLP-ResumeScreening", use_auth_token=True)
```

After this the hosted model will advertise `text-classification` and HF Inference will accept requests.

2) Quick manual fix (if you only have weights on the hub and you know the number of labels): upload a minimal `config.json` that declares the model is a classifier.

Minimal `config.json` example (edit values as appropriate):

```json
{
  "architectures": ["RobertaForSequenceClassification"],
  "num_labels": 2,
  "id2label": {"0": "Other", "1": "Target"},
  "label2id": {"Other": 0, "Target": 1},
  "finetuning_task": "text-classification"
}
```

Upload this `config.json` to the repo root (same place as `model.safetensors`). You can upload via the Hugging Face web UI (Repo -> Files -> Add file -> Upload) or with the Python API:

```python
from huggingface_hub import HfApi
api = HfApi()
api.upload_file(
    path_or_fileobj="config.json",
    path_in_repo="config.json",
    repo_id="Adel-Elgabry/NLP-ResumeScreening",
    repo_type="model",
    token="<YOUR_TOKEN>")
```

After uploading, the Inference API should accept `text-classification` for this repository.

Notes & troubleshooting
-----------------------
- If your model uses a different architecture (BERT, RoBERTa, etc.) change `architectures` accordingly (e.g. `BertForSequenceClassification`).
- If you don’t know labels, add an `id2label` mapping with placeholder names; or re-save your model with `AutoModelForSequenceClassification` so `config.json` is generated automatically.
- If the model is private, ensure `HF_HUB_TOKEN` has `read` and `write` access for uploading files and `inference` access for hosted inference.

If you want, I can generate a properly-formed `config.json` for you if you tell me the number of labels and label names — or I can push the file to the repo if you provide an `HF_HUB_TOKEN`.
