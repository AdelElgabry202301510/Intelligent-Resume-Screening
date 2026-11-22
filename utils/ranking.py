import os
from typing import Optional

import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity


def load_text_embedder(model_path: Optional[str], hf_model_id: Optional[str] = None, hf_api_token: Optional[str] = None):
    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        return load_transformers_fallback(model_path)

    from pathlib import Path
    local_model_path = Path(model_path) if model_path else None

    if local_model_path and local_model_path.exists():
        try:
            # Load only from local model weights to avoid network downloads.
            embedder = SentenceTransformer(str(local_model_path), local_files_only=True)
            return {"type": "sentence_transformer", "model": embedder}
        except Exception as exc:
            raise RuntimeError(
                "Failed to load a local sentence-transformers embedding model. "
                "Make sure the local model directory exists and contains the required files."
            ) from exc

    if hf_model_id:
        try:
            from huggingface_hub import InferenceClient
        except Exception as exc:
            from pathlib import Path
            local_path = Path(model_path) if model_path else None
            if local_path and local_path.exists():
                hf_model_id = None
            else:
                raise RuntimeError(
                    "Failed to import huggingface_hub for remote embedding inference. "
                    "Install huggingface_hub>=0.17.0 to call hosted models online."
                ) from exc
        else:
            hf_api_token = hf_api_token or os.environ.get("HF_HUB_TOKEN")
            client = InferenceClient(model=hf_model_id, provider="hf-inference", token=hf_api_token)
            return {"type": "remote", "inference": client, "model_id": hf_model_id}

    raise RuntimeError(
        "No local embedding model found. To avoid downloading weights, set HF_EMBEDDING_MODEL_ID to a hosted model id or provide a local model path."
    )


def load_transformers_fallback(model_path: str):
    try:
        from transformers import AutoConfig, AutoModel, AutoTokenizer
    except Exception as exc:
        raise RuntimeError(
            "Failed to import transformers for fallback embedding. "
            "Please check your torch/torchvision installation and make sure they are compatible. "
            "If you use CPU-only torch, install a matching torchvision CPU wheel."
        ) from exc

    model_source = resolve_model_source(model_path)
    model_dir = model_source.parent if model_source.is_file() else model_source

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)

    if model_source.is_file():
        if model_source.suffix == ".safetensors":
            try:
                from safetensors.torch import load_file as load_safetensors
            except ImportError as exc:
                raise RuntimeError(
                    "Safetensors is required to load the local .safetensors model file. "
                    "Install it with `pip install safetensors`."
                ) from exc

            state_dict = load_safetensors(str(model_source))
            model = AutoModel.from_config(config)
            model.load_state_dict(state_dict, strict=False)
        else:
            state_dict = torch.load(str(model_source), map_location="cpu")
            model = AutoModel.from_config(config)
            model.load_state_dict(state_dict, strict=False)
    else:
        model = AutoModel.from_pretrained(model_dir, local_files_only=True)

    model.eval()
    return {"type": "transformers", "tokenizer": tokenizer, "model": model}


def resolve_model_source(model_path: str):
    from pathlib import Path

    path = Path(model_path)
    if path.is_file():
        return path
    candidate = path / "pytorch_model.safetensors"
    if candidate.exists():
        return candidate
    candidate = path / "pytorch_model.bin"
    if candidate.exists():
        return candidate
    safetensors_files = list(path.glob("*.safetensors"))
    if safetensors_files:
        return safetensors_files[0]
    bin_files = list(path.glob("*.bin"))
    if bin_files:
        return bin_files[0]
    return path


def build_job_query(job_title: str, skills: str, description: str) -> str:
    parts = []
    if job_title:
        parts.append(job_title.strip())
    if skills:
        parts.append("Skills: " + skills.strip())
    if description:
        parts.append(description.strip())
    return " | ".join(parts)


def embed_texts(texts, embedder):
    if embedder["type"] == "sentence_transformer":
        embeddings = embedder["model"].encode(texts, convert_to_tensor=False, show_progress_bar=False, normalize_embeddings=True)
        return np.asarray(embeddings)

    if embedder["type"] == "remote":
        client = embedder["inference"]
        resp = client.feature_extraction(texts, model=embedder.get("model_id"))
        if resp is None:
            raise RuntimeError("Unexpected remote embedding response from Hugging Face.")
        embeddings = np.asarray(resp, dtype=float)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return embeddings / norms

    tokenizer = embedder["tokenizer"]
    model = embedder["model"]
    encoded = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**encoded)
    pooled = mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
    normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
    return normalized.cpu().numpy()


def mean_pool(last_hidden_state, attention_mask):
    attention_mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    sum_embeddings = torch.sum(last_hidden_state * attention_mask, dim=1)
    sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def compute_cosine_similarity(query_embedding, resume_embeddings):
    if resume_embeddings.ndim == 1:
        resume_embeddings = resume_embeddings.reshape(1, -1)
    query_embedding = np.asarray(query_embedding).reshape(1, -1)
    scores = cosine_similarity(query_embedding, resume_embeddings)[0]
    return [float(score) for score in scores]
