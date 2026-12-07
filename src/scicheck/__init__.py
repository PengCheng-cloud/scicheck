"""scicheck：用论文原文验证一个说法。

对外只需要用 ``Pipeline``：

    from scicheck import Pipeline
    p = Pipeline.load("data/corpus.jsonl")
    ans = p.answer("他汀类药物能降低低密度脂蛋白")
"""

from .pipeline import Pipeline, Answer

__all__ = ["Pipeline", "Answer"]
