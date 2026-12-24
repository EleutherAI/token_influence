"""Files kept in the gated Hugging Face dataset instead of git: anything holding training documents or model answers,
so this public repository never carries emergent-misalignment text into a training-data scrape. Each lives in the
dataset at the repository path its collector writes it to, which .gitignore keeps out of git."""
from pathlib import Path

from huggingface_hub import hf_hub_download

DATASET = "brendanlong/em-influence"


def released(path: str) -> Path:
    """A local copy of `path` from the gated dataset; needs a Hugging Face login with access to it."""
    return Path(hf_hub_download(DATASET, path, repo_type="dataset"))
