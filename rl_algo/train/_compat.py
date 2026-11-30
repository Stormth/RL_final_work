"""跨 transformers / TRL 版本的参数兼容。

为什么需要
----------
集群上的 transformers 已经是 v5，``TrainingArguments`` 与 ``GRPOConfig`` 的字段
在不同大版本间会增删（例如 ``warmup_ratio``）。与其锁版本，不如在构造前按签名过滤：
不支持的字段打警告后丢弃，而不是让整次训练崩在初始化阶段。
"""

from __future__ import annotations

import inspect
from typing import Any


def filtered_kwargs(target: Any, desired: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """只保留 ``target`` 构造函数接受的参数，返回 (保留的, 被丢弃的字段名)。"""
    try:
        allowed = set(inspect.signature(target).parameters)
    except (TypeError, ValueError):  # pragma: no cover - 极少见
        return dict(desired), []
    kept = {key: value for key, value in desired.items() if key in allowed}
    dropped = sorted(set(desired) - set(kept))
    return kept, dropped


def drop_unsupported(target: Any, desired: dict[str, Any], *, label: str) -> dict[str, Any]:
    """过滤并打印被丢弃的字段。"""
    kept, dropped = filtered_kwargs(target, desired)
    if dropped:
        print(f"[warn] 当前版本不支持 {label} 的字段，已忽略: {', '.join(dropped)}")
    return kept
