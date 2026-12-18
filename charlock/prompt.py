"""Prompt template shared by training and inference."""

FIRST = "第一人称"
THIRD = "第三人称"


def prompt_for(source: str, *, condition: dict | None = None) -> str:
    """Build the prompt used by the CharLock adapter."""
    prefix = ""
    if condition is not None:
        if condition["pov"] not in (FIRST, THIRD):
            raise ValueError("UNCERTAIN cannot be used in a training or inference prompt")
        anchors = "、".join(
            dict.fromkeys(term for terms in condition["anchors"].values() for term in terms)
        )
        prefix = f"### 视角：{condition['pov']}\n### 必保要素：{anchors or '无'}\n"
    return prefix + f"### 原文：\n{source}\n\n### 自然改写：\n"
