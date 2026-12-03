"""模型调用封装：真实模型与测试用的假模型共用同一接口。"""

from __future__ import annotations

from typing import Any


class BaseLLM:
    def chat(self, messages: list[dict[str, str]], *, temperature: float = 0.2, max_new_tokens: int = 768) -> str:
        raise NotImplementedError


class FakeLLM(BaseLLM):
    """按顺序返回预设回复，用于在不加载模型的情况下测试环境与策略。"""

    def __init__(self, responses: list[str], default: str = "") -> None:
        self.responses = list(responses)
        self.default = default
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages, *, temperature: float = 0.2, max_new_tokens: int = 768) -> str:
        self.calls.append(messages)
        if self.responses:
            return self.responses.pop(0)
        return self.default


class LocalLLM(BaseLLM):
    """本地 HuggingFace 模型（bf16，单卡）。"""

    def __init__(self, model_path: str, *, device: str = "cuda", load_in_4bit: bool = False) -> None:
        import torch  # noqa: F401  (延迟导入，CPU 环境也能 import 本模块)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True
        )
        self.model.eval()

    def chat(self, messages, *, temperature: float = 0.2, max_new_tokens: int = 768) -> str:
        import torch

        if isinstance(messages, str):
            text = messages
        elif getattr(self.tokenizer, "chat_template", None):
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:  # base 模型（如 DeepSeekMath）没有 chat template，退回纯文本拼接
            text = "\n\n".join(str(item.get("content", "")) for item in messages) + "\n"
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                top_p=0.95,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        generated = output[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True)


def is_code_like(text: str) -> bool:
    return "```" in text or "def " in text or "class " in text or "assert" in text


def message(role: str, content: str) -> dict[str, str]:
    return {"role": role, "content": content}


def as_messages(system: str, user: str) -> list[dict[str, str]]:
    return [message("system", system), message("user", user)]


def describe(llm: BaseLLM) -> dict[str, Any]:
    return {"type": type(llm).__name__}
