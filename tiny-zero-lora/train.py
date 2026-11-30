import json
import os
from pathlib import Path
from typing import cast

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer, PreTrainedTokenizerBase, TrainerCallback, TrainerControl, TrainerState, TrainingArguments
from transformers.trainer_callback import PrinterCallback
from trl import GRPOConfig, GRPOTrainer
import re
from train_callback import TrainingMonitorCallback

# TRL forwards trainer metadata and every dataset column to both callbacks.
def format_reward_func(completions: list[str], **kwargs: object) -> list[float | None]:
    """Reward the expected thinking and answer tags; the prompt already ends in <think>."""
    pattern = r"^<think>([^<]*(?:<(?!/?think>)[^<]*)*)</think>\n<answer>([\s\S]*?)</answer>$"
    return [1.0 if re.search(pattern, "<think>" + completion, re.DOTALL) else 0.0 for completion in completions]


def equation_reward_func(completions: list[str], target: list[int], nums: list[list[int]], **kwargs: object) -> list[float | None]:
    """Reward expressions that use every supplied number once and evaluate to the target."""
    rewards: list[float | None] = []

    for completion, expected, numbers in zip(completions, target, nums):
        match = re.search(r"<answer>(.*?)</answer>", completion, re.DOTALL)
        if match is None:
            rewards.append(0.0)
            continue

        expression = match.group(1).strip()
        used_numbers = [int(number) for number in re.findall(r"\d+", expression)]
        if sorted(used_numbers) != sorted(numbers) or re.fullmatch(r"[0-9+\-*/()\s]+", expression) is None or "**" in expression or "//" in expression:
            rewards.append(0.0)
            continue

        try:
            result = eval(expression, {"__builtins__": None}, {})
            rewards.append(1.0 if abs(float(result) - expected) < 1e-5 else 0.0)
        except (ArithmeticError, SyntaxError, TypeError, ValueError):
            rewards.append(0.0)

    return rewards



def generate_r1_prompt(tokenizer: PreTrainedTokenizerBase, numbers: list[int], target: int) -> dict[str, str | int]:
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Think through the problem before answering."},
        {"role": "user", "content": f"Using the numbers {numbers}, create an expression that equals {target}. Use only basic arithmetic (+, -, *, /) and each number exactly once. Show your work in <think> </think> tags. Return only the expression, without an equals sign, in <answer> </answer> tags, for example <answer> (1 + 2) / 3 </answer>."},
        {"role": "assistant", "content": "Let me solve this step by step.\n<think>"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, continue_final_message=True)
    return {"prompt": cast(str, prompt), "target": target}


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def main() -> None:
    # Smoke mode (TZ_SMOKE=1) shrinks every knob so a run finishes in minutes.
    smoke = os.environ.get("TZ_SMOKE", "0") == "1"

    # Write everything under the mounted Modal Volume so it survives the container.
    output_dir = os.environ.get("TZ_OUTPUT_DIR", "/data/qwen-r1-aha-moment-smoke" if smoke else "/data/qwen-r1-aha-moment")
    model_id = "Qwen/Qwen2.5-3B-Instruct"
    max_prompt_length = 256
    max_completion_length = _env_int("TZ_MAX_COMPLETION", 256 if smoke else 1024)
    dataset_size = _env_int("TZ_DATASET_SIZE", 200 if smoke else 2000)
    max_steps = _env_int("TZ_MAX_STEPS", 2 if smoke else 2000)
    eval_steps = _env_int("TZ_EVAL_STEPS", 10)
    eval_size = _env_int("TZ_EVAL_SIZE", 8 if smoke else 200)
    # TRL requires (per_device_train_batch_size * grad_accum * world_size) % num_generations == 0.
    num_generations = _env_int("TZ_NUM_GENERATIONS", 4 if smoke else 16)
    per_device_train_batch_size = _env_int("TZ_BATCH_SIZE", 4 if smoke else 16)
    gradient_accumulation_steps = _env_int("TZ_GRAD_ACCUM", 1 if smoke else 2)
    per_device_eval_batch_size = min(eval_size, 100)


    dataset = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train")
    dataset = dataset.shuffle(seed=42).select(range(min(dataset_size, len(dataset))))

    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token

    dataset = dataset.map(lambda row: generate_r1_prompt(tokenizer, row["nums"], row["target"]))
    dataset = dataset.filter(lambda row: len(tokenizer.encode(row["prompt"], add_special_tokens=False)) <= max_prompt_length)
    dataset_split = dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = dataset_split["train"]
    eval_dataset = dataset_split["test"].select(range(min(eval_size, len(dataset_split["test"]))))

    grpo_config: GRPOConfig = GRPOConfig(
        output_dir=output_dir,
        model_init_kwargs={"dtype": "bfloat16", "attn_implementation": "sdpa"},
        learning_rate=2e-5,
        max_steps=max_steps,
        lr_scheduler_type="linear",
        num_train_epochs=1,
        logging_steps=1,
        eval_strategy="steps",
        eval_steps=eval_steps,
        eval_on_start=not smoke,
        per_device_eval_batch_size=per_device_eval_batch_size,
        num_generations_eval=1,
        disable_tqdm=True,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_generations=num_generations,
        gradient_checkpointing=False,
        bf16=True,
        max_completion_length=max_completion_length,
        temperature=1.0,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.3,
        vllm_max_model_length=max_prompt_length + max_completion_length,
        beta=0.001,
        save_steps=_env_int("TZ_SAVE_STEPS", 50),
        save_total_limit=2,
        logging_dir=f"{output_dir}/logs",
        report_to="none",
    )

    peft_config: LoraConfig = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )

    trainer = GRPOTrainer(
        model=model_id,
        reward_funcs=[format_reward_func, equation_reward_func],
        args=grpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[TrainingMonitorCallback()],
    )
    trainer.remove_callback(PrinterCallback)
    trainer.model.print_trainable_parameters()

    # Resume from the newest checkpoint under output_dir if one exists (TZ_RESUME=1).
    resume = os.environ.get("TZ_RESUME", "0") == "1" and any(Path(output_dir).glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=True if resume else None)

    if trainer.state.global_step % eval_steps != 0:
        trainer.evaluate()

    trainer.save_state()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Provenance + full log history, persisted next to the adapter.
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    provenance = {
        "model_id": model_id,
        "smoke": smoke,
        "max_steps": max_steps,
        "num_generations": num_generations,
        "per_device_train_batch_size": per_device_train_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "max_completion_length": max_completion_length,
        "lora": {"r": peft_config.r, "alpha": peft_config.lora_alpha, "dropout": peft_config.lora_dropout,
                 "target_modules": sorted(peft_config.target_modules)},
        "trainable_params": trainable,
        "total_params": total,
        "repo_revision": os.environ.get("TZ_GIT_REV", "unknown"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "peak_memory_gib": torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0,
    }
    Path(output_dir, "provenance.json").write_text(json.dumps(provenance, indent=2))
    Path(output_dir, "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))


if __name__ == "__main__":
    main()