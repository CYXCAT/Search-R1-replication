"""TinyZero-LoRA on Modal.

Smoke test (L40S, 2 steps, tiny eval):
    TZ_SMOKE=1 modal run modal_train.py::train
Check the saved adapter loads in a fresh container:
    TZ_SMOKE=1 modal run modal_train.py::check_adapter
Full run (review GPU/timeout first):
    TZ_GPU=A100-80GB TZ_TIMEOUT=43200 modal run modal_train.py::train
"""
import os
import subprocess
from pathlib import Path

import modal


SOURCE_DIR = Path(__file__).parent
GPU = os.environ.get("TZ_GPU", "L40S")
TIMEOUT = int(os.environ.get("TZ_TIMEOUT", "1800"))
# Forward the run knobs (TZ_*) from the local shell into the container.
RUN_ENV = {k: v for k, v in os.environ.items() if k.startswith("TZ_")}


def _git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE_DIR, text=True).strip()
    except Exception:
        return "unknown"


RUN_ENV.setdefault("TZ_GIT_REV", _git_rev())

app = modal.App("llm-post-training")
volume = modal.Volume.from_name("llm-post-training", create_if_missing=True)

image = (
    modal.Image
        .from_registry("nvidia/cuda:13.1.1-devel-ubuntu24.04", add_python="3.12")
        .apt_install("libnuma1")
        .pip_install_from_requirements(str(SOURCE_DIR / "requirements.txt"))
        .env({"HF_HOME": "/data/huggingface", "PYTHONPATH": "/app", **RUN_ENV}).workdir("/app")
        .add_local_file(SOURCE_DIR / "train.py", "/app/train.py")
        .add_local_file(SOURCE_DIR / "train_callback.py", "/app/train_callback.py")
)


@app.function(image=image, gpu=GPU, cpu=8, memory=32768, timeout=TIMEOUT, volumes={"/data": volume})
def train() -> None:
    from train import main

    main()
    volume.commit()


@app.function(image=image, gpu=GPU, cpu=4, memory=32768, timeout=900, volumes={"/data": volume})
def check_adapter() -> None:
    """Load the saved adapter in a fresh container and solve a few held-out-style prompts."""
    import json

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from train import equation_reward_func, generate_r1_prompt

    smoke = os.environ.get("TZ_SMOKE", "0") == "1"
    out = os.environ.get("TZ_OUTPUT_DIR", "/data/qwen-r1-aha-moment-smoke" if smoke else "/data/qwen-r1-aha-moment")
    volume.reload()
    print("Files under", out, ":", sorted(p.name for p in Path(out).iterdir()))
    provenance = Path(out, "provenance.json")
    if provenance.exists():
        print(provenance.read_text())

    tokenizer = AutoTokenizer.from_pretrained(out, padding_side="left")
    base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct", dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, out).eval()
    print("Adapter loaded:", model.active_adapters)

    examples = [([19, 36, 55, 7], 65), ([2, 3, 4], 14), ([10, 5, 2], 25)]
    prompts = [generate_r1_prompt(tokenizer, nums, target)["prompt"] for nums, target in examples]
    batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.no_grad():
        generated = model.generate(**batch, max_new_tokens=256, do_sample=False)
    completions = tokenizer.batch_decode(generated[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
    rewards = equation_reward_func(completions, target=[t for _, t in examples], nums=[n for n, _ in examples])
    for (nums, target), completion, reward in zip(examples, completions, rewards):
        print(json.dumps({"nums": nums, "target": target, "reward": reward, "completion": completion}, indent=2))
