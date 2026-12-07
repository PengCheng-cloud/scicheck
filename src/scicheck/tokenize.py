"""分词。

英文：按词切开，去掉停用词，再做一点很轻的词干化（把 reduce/reduced/reduces 之类
归到同一个词）。
中文：不装分词库，用「单字 + 相邻两字」的切法（bigram）。例如「低密度脂蛋白」
会切成 低/密/度/脂/蛋/白 + 低密/密度/度脂/脂蛋/蛋白。

为什么不用 jieba 这类分词器：这个项目要能整机离线跑，少一个依赖就少一处装不上的
可能；bigram 对短句检索已经够用，代价是会多一点噪声词。
"""

from __future__ import annotations

import re
from typing import Iterable, List

_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_LATIN = re.compile(r"[a-z0-9]+")

# 英文停用词：只保留“几乎没有信息量”的那些
EN_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "by",
    "at", "as", "is", "are", "was", "were", "be", "been", "being", "it", "its",
    "this", "that", "these", "those", "we", "our", "they", "their", "from",
    "than", "then", "which", "who", "whom", "can", "could", "may", "might",
    "will", "would", "should", "do", "does", "did", "has", "have", "had",
    "not", "no", "but", "also", "such", "between", "among", "into", "about",
    "there", "here", "both", "each", "more", "most", "some", "any", "all",
    "however", "therefore", "although", "while", "when", "where", "how",
}

# 中文停用字：单独出现时几乎不带信息
ZH_STOPWORDS = set("的了是在和与也对中有等被及或为把从到而并且还很更最这那其也就都又及其")

_ZH_STOP_BIGRAMS = {
    "我们", "他们", "这个", "那个", "以及", "可以", "没有", "已经", "通过",
    "进行", "其中", "这些", "那些", "一个", "一种", "是一", "的是", "了的",
}


def _stem(word: str) -> str:
    """极简词干化：只处理最常见的复数 / 过去式 / 进行时后缀。"""
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    if word.endswith("ing") and len(word) > 5:
        word = word[:-3]
    elif word.endswith("ed") and len(word) > 4:
        word = word[:-2]
    # 去掉词尾的 e，让 reduce / reduced 落到同一个形式
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word


def _zh_tokens(run: str) -> List[str]:
    chars = [c for c in run if c not in ZH_STOPWORDS]
    out = list(chars)
    for i in range(len(run) - 1):
        bg = run[i:i + 2]
        if bg in _ZH_STOP_BIGRAMS:
            continue
        if bg[0] in ZH_STOPWORDS and bg[1] in ZH_STOPWORDS:
            continue
        out.append(bg)
    return out


def tokenize(text: str) -> List[str]:
    """把一段文本切成检索用的词条列表。"""
    text = (text or "").lower()
    toks: List[str] = []
    for m in _CJK_RUN.finditer(text):
        toks.extend(_zh_tokens(m.group()))
    for w in _LATIN.findall(text):
        if w in EN_STOPWORDS or len(w) < 2:
            continue
        if w.isdigit():
            toks.append(w)
            continue
        toks.append(_stem(w))
    return toks


def normalize_numbers(text: str) -> List[str]:
    """抽取文本里的数字（用于检查说法和原文的数字是否对得上）。"""
    return [n for n in re.findall(r"\d+(?:\.\d+)?", text or "")]


def is_chinese(text: str) -> bool:
    return bool(_CJK_RUN.search(text or ""))


def content_words(tokens: Iterable[str]) -> List[str]:
    return [t for t in tokens if t.strip()]
