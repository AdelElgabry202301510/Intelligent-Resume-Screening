import torch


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


def load_roberta_classifier(model_path: str):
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
    return tokenizer, model


def predict_category(text: str, tokenizer, model):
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
