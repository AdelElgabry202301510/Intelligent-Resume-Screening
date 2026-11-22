import os
import torch
from pathlib import Path
from typing import Optional


def resolve_model_source(model_path: str):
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


def local_model_available(model_path: Optional[str]) -> bool:
    if not model_path:
        return False
    model_source = resolve_model_source(model_path)
    if model_source.is_file():
        return True
    if model_source.is_dir():
        tokenizer_files = [
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
            "merges.txt",
            "spiece.model",
            "tokenizer.model",
        ]
        if any((model_source / fname).exists() for fname in tokenizer_files):
            return True
        if (model_source / "config.json").exists():
            return True
        if any(model_source.glob("*.bin")) or any(model_source.glob("*.safetensors")):
            return True
    return False


def load_roberta_classifier(
    model_path: Optional[str],
    hf_model_id: Optional[str] = None,
    hf_api_token: Optional[str] = None,
):
    if hf_model_id:
        try:
            from huggingface_hub import InferenceClient
        except Exception as exc:
            if local_model_available(model_path):
                hf_model_id = None
            else:
                raise RuntimeError(
                    "Failed to import huggingface_hub for remote classifier inference. "
                    "Install huggingface_hub>=0.17.0 to call hosted models online."
                ) from exc
        else:
            hf_api_token = hf_api_token or os.environ.get("HF_HUB_TOKEN")
            client = InferenceClient(model=hf_model_id, provider="hf-inference", token=hf_api_token)
            return {"type": "remote", "inference": client, "model_id": hf_model_id}

    try:
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    except Exception as exc:
        raise RuntimeError(
            "Failed to import transformers for classifier loading. "
            "Please check your torch/torchvision installation and make sure they are compatible. "
            "For CPU-only Windows use a matching torchvision CPU wheel."
        ) from exc

    model_source = resolve_model_source(model_path)
    if model_source.is_file():
        config = AutoConfig.from_pretrained(model_source.parent, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(model_source.parent, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_source,
            config=config,
            local_files_only=True,
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_source,
            local_files_only=True,
        )
    model.eval()
    return {"type": "local", "tokenizer": tokenizer, "model": model}


def predict_category(text: str, classifier_backend):
    if classifier_backend["type"] == "remote":
        client = classifier_backend["inference"]
        resp = client.text_classification(text, model=classifier_backend.get("model_id"))
        if not resp or not isinstance(resp, list):
            raise RuntimeError("Unexpected remote inference response from Hugging Face.")

        top_prediction = resp[0]
        # support both object-like and dict-like responses
        if hasattr(top_prediction, "label"):
            label = getattr(top_prediction, "label")
            score = getattr(top_prediction, "score", 0.0)
        else:
            label = top_prediction.get("label", "unknown")
            score = top_prediction.get("score", 0.0)

        best_score = float(score) * 100.0
        return label, best_score

    tokenizer = classifier_backend["tokenizer"]
    model = classifier_backend["model"]
    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=512,
        return_tensors="pt",
    )
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=-1)[0]
        best_index = int(torch.argmax(probabilities).item())
        best_score = float(probabilities[best_index].item()) * 100.0

    label_map = getattr(model.config, "id2label", None) or {}
    label = label_map.get(str(best_index), str(best_index))
    return label, best_score
