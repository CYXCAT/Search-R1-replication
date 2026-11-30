"""Colocated vLLM generator that serves the current LoRA adapter."""
from __future__ import annotations

from .rollout import STOP_STRINGS


class VLLMGenerator:
    def __init__(self, model_id: str, max_model_len: int, gpu_memory_utilization: float, max_lora_rank: int = 16,
                 seed: int = 0, enable_lora: bool = True, sleep_mode: bool = False):
        from vllm import LLM

        self.llm = LLM(model=model_id, dtype="bfloat16", max_model_len=max_model_len, seed=seed,
                       gpu_memory_utilization=gpu_memory_utilization, enable_prefix_caching=True,
                       enable_lora=enable_lora, max_lora_rank=max_lora_rank, max_loras=1,
                       enable_sleep_mode=sleep_mode)
        self.lora = None
        self._lora_id = 0
        self.sleeping = False

    def set_adapter(self, path: str | None) -> None:
        from vllm.lora.request import LoRARequest

        if path is None:
            self.lora = None
            return
        self._lora_id += 1  # new id -> vLLM loads the new weights instead of a cached adapter
        self.lora = LoRARequest(f"policy-{self._lora_id}", self._lora_id, path)

    def sleep(self) -> None:
        if not self.sleeping:
            self.llm.sleep(level=1)
            self.sleeping = True

    def wake(self) -> None:
        if self.sleeping:
            self.llm.wake_up()
            self.sleeping = False

    def make_generate(self, temperature: float, top_p: float = 1.0, stop: list[str] | None = STOP_STRINGS):
        from vllm import SamplingParams

        greedy = temperature == 0.0

        def generate(prompts: list[list[int]], max_tokens: list[int]) -> list[list[int]]:
            params = [SamplingParams(max_tokens=m, temperature=0.0 if greedy else temperature,
                                     top_p=1.0 if greedy else top_p, stop=stop,
                                     include_stop_str_in_output=True) for m in max_tokens]
            outs = self.llm.generate([{"prompt_token_ids": p} for p in prompts], sampling_params=params,
                                     lora_request=self.lora, use_tqdm=False)
            return [list(o.outputs[0].token_ids) for o in outs]

        return generate
