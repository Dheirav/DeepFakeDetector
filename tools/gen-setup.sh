#!/usr/bin/env bash
# Build the separate image-generation environment (kept outside the repo and out of
# venv-linux, which must not get pip installs): a venv with torch, diffusers and
# transformers, then the SD 1.5 inpainting weights (fp16, no safety checker).
# GPU job later, but this setup is network and disk only. Start it detached:
#   setsid nohup tools/gen-setup.sh >/dev/null 2>&1 &
# Watch with: tools/gen-setup-progress.sh --watch
V=$HOME/venvs/gen; L=$HOME/venvs/gen-setup.log; S=$HOME/venvs/gen-status.log
mkdir -p "$HOME/venvs"; : > "$S"; : > "$L"
step() { echo "$1 $(date +%s)" >> "$S"; }
step start
python3 -m venv "$V" >> "$L" 2>&1 || { step FAILED-venv; exit 1; }
step venv-done
"$V/bin/pip" install --quiet torch torchvision --extra-index-url https://download.pytorch.org/whl/cu128 >> "$L" 2>&1 || { step FAILED-torch; exit 1; }
step torch-done
"$V/bin/pip" install --quiet diffusers transformers accelerate safetensors pillow numpy huggingface_hub >> "$L" 2>&1 || { step FAILED-libs; exit 1; }
step libs-done
"$V/bin/python" - >> "$L" 2>&1 <<'PY' || { step FAILED-model; exit 1; }
from huggingface_hub import snapshot_download
snapshot_download("stable-diffusion-v1-5/stable-diffusion-inpainting",
    allow_patterns=["model_index.json","scheduler/*","tokenizer/*","*/config.json",
    "unet/diffusion_pytorch_model.fp16.safetensors","vae/diffusion_pytorch_model.fp16.safetensors",
    "text_encoder/model.fp16.safetensors"])
PY
step model-done
"$V/bin/python" -c "import torch,diffusers,transformers;print('smoke',torch.__version__,torch.cuda.is_available(),diffusers.__version__,transformers.__version__)" >> "$L" 2>&1 || { step FAILED-smoke; exit 1; }
step ALLDONE
