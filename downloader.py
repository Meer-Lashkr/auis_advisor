from huggingface_hub import snapshot_download
from pathlib import Path

# Create directory
mistral_path = Path.home().joinpath('mistral_models', 'Mistral-7B-v0.1')
mistral_path.mkdir(parents=True, exist_ok=True)

# Download ALL files (no filtering - safer)
snapshot_download(
    repo_id="mistralai/Mistral-7B-v0.1",  # Base model (matches your adapter)
    local_dir=mistral_path,
    local_dir_use_symlinks=False  # Real files, not symlinks
)

print(f"✅ Model downloaded to: {mistral_path}")
