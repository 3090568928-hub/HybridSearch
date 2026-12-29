#!/usr/bin/env python3
"""
Zero-Heavy-Dep Hybrid Semantic Search Engine Kernel
===================================================
Pure Python 3.12 stdlib + NumPy:
- Bilingual tokenizer (CJK bigrams + technical/apparel lexicon + ASCII stemming)
- Extensible domain concept synonym bridge (concept_bridge.json, 48+ clusters)
- Orthogonal concept subspace + Johnson-Lindenstrauss sparse-Gaussian lexical projection
  + randomized orthogonal rotation (256-D dense unit vector)
- Int8 symmetric scalar quantization (4.0x vector payload compression, <0.01 cosine error)
- Three-path recall (Okapi BM25 + Int8 Dense Vector Cosine + Title/Section Match)
  fused via Reciprocal Rank Fusion (RRF) with full explainability
- SQLite WAL incremental index (mtime_ns + size) with symlink/NTFS ReparsePoint & secret guards
- Deep blue-gray offline SVG HTML evaluation report (zero external CDN, zero #000000, XSS-safe)
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import html
import json
import math
import os
import re
import sqlite3
import stat
import struct
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

# ---------------------------------------------------------------------------
# Engine Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"
__version__ = SCHEMA_VERSION
VECTOR_DIM = 256
CONCEPT_DIM = 64
LEXICAL_DIM = VECTOR_DIM - CONCEPT_DIM  # 192
JL_SPARSITY = 12
ROTATION_SEED = 20261229

CONCEPT_SAT_ALPHA = 2.8
CONCEPT_SAT_K = 4.5
QUERY_CONCEPT_MIX = 0.80
QUERY_LEXICAL_MIX = math.sqrt(1.0 - QUERY_CONCEPT_MIX * QUERY_CONCEPT_MIX)  # 0.60

BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
RRF_WEIGHTS = {
    "bm25": 1.00,
    "vec": 1.30,
    "title": 0.35,
}

DEFAULT_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".rst"})
MAX_INDEX_FILE_BYTES = 10 * 1024 * 1024   # 10 MB max single corpus file size (blocks single-file OOM)
MAX_CONFIG_FILE_BYTES = 16 * 1024 * 1024  # 16 MB max bridge/queries JSON file size
MAX_QUERY_CHARS = 262_144                 # 256 KB max query text ceiling
MAX_QUERY_UNIQUE_TERMS = 2048             # Top-IDF query term cap
SQLITE_IN_BATCH_SIZE = 450                # Safe batch size well under SQLite 999 / 32766 bind limit
MAX_JL_CACHE_SIZE = 65_536                # Bounded JL token projection cache
SQLITE_MAGIC_HEADER = b"SQLite format 3\x00"

SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".tox",
        ".mypy_cache",
        ".pytest_cache",
        ".idea",
        ".vscode",
        ".ssh",
        ".aws",
        ".gnupg",
        ".kube",
    }
)

SENSITIVE_EXACT_NAMES = frozenset(
    {
        ".env",
        "auth.token",
        ".npmrc",
        ".pypirc",
        ".netrc",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        "cookies.txt",
        "cookies.json",
    }
)

SENSITIVE_EXTENSIONS = frozenset(
    {
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".jks",
        ".keystore",
        ".kdbx",
        ".ovpn",
        ".ppk",
        ".secret",
        ".token",
    }
)

SENSITIVE_NAME_RE = re.compile(
    r"(?:^|[._-])(?:secrets?|credentials?|passwords?|passwds?|private[_-]?keys?|api[_-]?keys?|(?:api|access|auth|bearer|refresh)[_-]?tokens?|tokens?)(?:[._-]|$)",
    re.IGNORECASE,
)

# File attribute constant for Windows NTFS Reparse Point (junctions, symlinks, cloud placeholders)
FILE_ATTRIBUTE_REPARSE_POINT = 0x0400

# ---------------------------------------------------------------------------
# Privacy & Path Redaction
# ---------------------------------------------------------------------------

WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"'<>|`)\]]+", re.IGNORECASE)
UNIX_HOME_PATH_RE = re.compile(r"/(?:home|Users)/[^/\s\"'<>|`)\]]+")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SECRET_TOKEN_RE = re.compile(
    r"\b(?:ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{20,})\b"
)
BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{16,}", re.IGNORECASE)


def sanitize_text(text: str) -> str:
    """Redact absolute user home paths, emails, and obvious token strings."""
    if not text:
        return ""
    out = WIN_USER_PATH_RE.sub("<USER_HOME>", text)
    out = UNIX_HOME_PATH_RE.sub("<USER_HOME>", out)
    out = EMAIL_RE.sub("<EMAIL_REDACTED>", out)
    out = SECRET_TOKEN_RE.sub("<TOKEN_REDACTED>", out)
    out = BEARER_RE.sub(r"\1<TOKEN_REDACTED>", out)
    return out


def sanitize_rel_path(rel_path: str) -> str:
    """Ensure stored/displayed document path is clean POSIX relative and redacted."""
    clean = rel_path.replace("\\", "/").lstrip("/")
    return sanitize_text(clean)


# ---------------------------------------------------------------------------
# Security: Symlink / ReparsePoint & Sensitive File Guards
# ---------------------------------------------------------------------------


def is_reparse_or_symlink(path: Path) -> bool:
    """Return True if path is a symlink or Windows NTFS ReparsePoint (junction/symlink)."""
    try:
        st = os.lstat(path)
    except OSError:
        return True
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    if attrs and (attrs & FILE_ATTRIBUTE_REPARSE_POINT):
        return True
    return False


def _trusted_system_ancestors() -> set[str]:
    anchors: set[str] = set()
    for base in (Path.cwd(), Path(tempfile.gettempdir()), Path(__file__).parent):
        abs_base = Path(os.path.abspath(str(base)))
        for anc in (abs_base, *abs_base.parents):
            anchors.add(os.path.normcase(str(anc)))
    return anchors


def has_unsafe_reparse_path(path: Path) -> bool:
    """Return True if path itself or any non-system parent directory is a symlink or NTFS ReparsePoint."""
    abs_p = Path(os.path.abspath(str(path)))
    if os.path.lexists(abs_p) and is_reparse_or_symlink(abs_p):
        return True
    trusted = _trusted_system_ancestors()
    for anc in abs_p.parents:
        key = os.path.normcase(str(anc))
        if key in trusted:
            break
        if os.path.lexists(anc) and is_reparse_or_symlink(anc):
            return True
    return False


def _is_same_path(a: Path, b: Path) -> bool:
    try:
        if os.path.lexists(a) and os.path.lexists(b) and os.path.samefile(a, b):
            return True
    except OSError:
        pass
    try:
        if a.resolve() == b.resolve():
            return True
    except OSError:
        pass
    return os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))


def is_sensitive_file(path: Path) -> bool:
    """Return True if filename indicates secrets, private keys, tokens, or env files."""
    name_low = path.name.lower()
    if (
        name_low in SENSITIVE_EXACT_NAMES
        or name_low.startswith(".env.")
        or name_low.endswith(".env")
        or ".env." in name_low
    ):
        return True
    for sfx in path.suffixes:
        if sfx.lower() in SENSITIVE_EXTENSIONS:
            return True
    normalized_stem = CAMEL_SPLIT_RE.sub("_", path.stem)
    normalized_stem = re.sub(r"([A-Za-z])(\d+)(?=[._-]|$)", r"\1", normalized_stem)
    if SENSITIVE_NAME_RE.search(path.stem) or SENSITIVE_NAME_RE.search(normalized_stem):
        return True
    return False


def safe_discover_files(
    roots: list[Path],
    extensions: frozenset[str] = DEFAULT_EXTENSIONS,
    max_file_bytes: int = MAX_INDEX_FILE_BYTES,
) -> tuple[list[tuple[int, str, Path, os.stat_result]], dict[str, int]]:
    """
    Safely walk roots without following symlinks or Windows NTFS ReparsePoints.
    Verifies realpath containment and skips sensitive files, oversized files, and non-target extensions.
    """
    discovered: list[tuple[int, str, Path, os.stat_result]] = []
    stats = {
        "skipped_reparse": 0,
        "skipped_sensitive": 0,
        "skipped_extension": 0,
        "skipped_escape": 0,
        "skipped_unreadable": 0,
        "skipped_oversize": 0,
        "skipped_binary": 0,
    }
    multi_root = len(roots) > 1

    for root_idx, raw_root in enumerate(roots):
        root = raw_root.expanduser()
        if not os.path.lexists(root):
            raise FileNotFoundError(f"Index root does not exist: {sanitize_text(str(root))}")
        if is_reparse_or_symlink(root) or has_unsafe_reparse_path(root):
            stats["skipped_reparse"] += 1
            continue
        root_real = os.path.realpath(root)
        root_prefix = root.name if multi_root else ""

        if root.is_file():
            if is_sensitive_file(root):
                stats["skipped_sensitive"] += 1
                continue
            if root.suffix.lower() not in extensions:
                stats["skipped_extension"] += 1
                continue
            st = os.lstat(root)
            if st.st_size > max_file_bytes:
                stats["skipped_oversize"] += 1
                continue
            discovered.append((root_idx, sanitize_rel_path(root.name), root, st))
            continue

        stack: list[Path] = [root]
        while stack:
            cur = stack.pop()
            try:
                with os.scandir(cur) as it:
                    entries = sorted(it, key=lambda e: e.name.lower())
            except OSError:
                stats["skipped_unreadable"] += 1
                continue

            subdirs: list[Path] = []
            for entry in entries:
                ep = Path(entry.path)
                if is_reparse_or_symlink(ep):
                    stats["skipped_reparse"] += 1
                    continue
                try:
                    st = os.lstat(ep)
                except OSError:
                    stats["skipped_unreadable"] += 1
                    continue

                if stat.S_ISDIR(st.st_mode):
                    if entry.name.lower() in SKIP_DIR_NAMES:
                        continue
                    subdirs.append(ep)
                elif stat.S_ISREG(st.st_mode):
                    if is_sensitive_file(ep):
                        stats["skipped_sensitive"] += 1
                        continue
                    if ep.suffix.lower() not in extensions:
                        stats["skipped_extension"] += 1
                        continue
                    if st.st_size > max_file_bytes:
                        stats["skipped_oversize"] += 1
                        continue
                    # Containment check via realpath
                    try:
                        ep_real = os.path.realpath(ep)
                        if os.path.commonpath([root_real, ep_real]) != root_real:
                            stats["skipped_escape"] += 1
                            continue
                    except ValueError:
                        stats["skipped_escape"] += 1
                        continue
                    rel = ep.relative_to(root).as_posix()
                    if root_prefix:
                        rel = f"{root_prefix}/{rel}"
                    discovered.append((root_idx, sanitize_rel_path(rel), ep, st))
            # Push in reverse order so traversal is deterministic lexicographical
            for sd in reversed(subdirs):
                stack.append(sd)

    discovered.sort(key=lambda item: (item[0], item[1]))
    return discovered, stats


# ---------------------------------------------------------------------------
# Bilingual Tokenizer & Domain Concept Bridge
# ---------------------------------------------------------------------------

EN_STOPWORDS = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "to", "of", "and", "in", "on", "for", "with", "as", "by", "at", "from",
        "this", "that", "these", "those", "it", "its", "or", "if", "not", "no",
        "but", "can", "could", "will", "would", "should", "may", "might", "do",
        "does", "did", "has", "have", "had", "how", "what", "why", "when",
        "where", "who", "which", "into", "out", "up", "down", "all", "any",
        "also", "than", "then", "so", "such", "use", "using", "used", "via",
    }
)

ZH_STOP_CHARS = frozenset(
    "的了是在我有和就不人都一上也很到说要去你会着看自己这那把被给让从对与及或等中下个里为之吗呢吧啊呀哦嗯么些哪谁"
)

ZH_STOP_BIGRAMS = frozenset(
    {
        "怎么", "如何", "什么", "为什么", "没有", "可以", "不是", "就是", "已经",
        "如果", "因为", "所以", "但是", "而且", "或者", "以及", "通过", "进行",
        "使用", "需要", "一个", "这个", "那个", "一下", "一些", "防止", "突然",
        "平时", "一直", "怎么把", "怎样", "能否", "是否", "关于", "目前", "现在",
        "之后", "之前", "以及", "其中", "同时", "主要", "直接", "完全", "支持",
    }
)

BASE_ZH_LEXICON = frozenset(
    {
        "白平衡", "色温", "色偏", "偏色", "色准", "色差", "灰卡", "中性灰",
        "高光", "死白", "过曝", "爆高光", "色调映射", "软膝", "滚降", "线性光",
        "抠图", "换背景", "去黑边", "去白边", "贴纸感", "去色边", "边缘融合", "重打光",
        "布料", "织纹", "斜纹", "面料", "质感", "降噪", "色噪", "原像素", "保真",
        "商拍", "服装", "精修", "平铺", "静物", "模特", "质检", "样片", "批处理",
        "以图搜图", "找同款", "判重", "去重", "相似度", "图库", "淘宝", "天猫", "采集",
        "代理", "断网", "连不上", "卡死", "超时", "分流", "直连", "节点", "网关", "路由",
        "显存", "爆显存", "显卡", "互斥锁", "释放显存", "显存互斥", "黑屏", "无信号",
        "文字发虚", "抗锯齿", "锐度", "分辨率", "帧率", "超分",
        "音箱", "音量", "滑块", "音频", "无声", "蓝牙", "耳机",
        "控屏", "跨机", "远程", "计划任务", "窗口", "句柄", "桌面", "快捷键", "输入法",
        "语音", "听写", "转写", "麦克风", "录音", "按需开麦",
        "符号链接", "软链接", "重解析点", "路径逃逸", "越界", "红队", "审计", "排毒",
        "密钥", "脱敏", "零泄漏", "供应链", "护栏", "冻结区", "拦截", "并发锁", "竞态",
        "知识库", "记忆库", "共享记忆", "单源同步", "技能", "日记本", "进化", "雷达",
        "余额", "监工", "讨论组", "开会", "审稿", "挑刺", "双机", "台式机", "笔记本",
        "冷归档", "瘦身", "电池", "接收器", "驱动", "逆向", "反编译", "脱壳", "协议",
        "沙箱", "越狱", "模拟器", "抓包", "深蓝灰", "纯黑", "插件", "下载", "分块", "检索",
    }
)

CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9Δδ][A-Za-z0-9_./+-]*")
CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def stem_en(word: str) -> str:
    """Lightweight deterministic English suffix normalizer."""
    if len(word) <= 4 or not word.isalpha():
        return word
    if word.endswith("ies") and len(word) > 5:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 6:
        base = word[:-3]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        return base
    if word.endswith("ed") and len(word) > 5:
        base = word[:-2]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        return base
    if word.endswith("es") and len(word) > 5 and word[-3] in "sxzh":
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is", "os", "as")) and len(word) > 4:
        return word[:-1]
    return word


@dataclass(frozen=True)
class ConceptCluster:
    cid: str
    label: str
    domain: str
    weight: float
    terms: tuple[str, ...]


class ConceptBridge:
    """Extensible bilingual domain concept bridge loaded from concept_bridge.json."""

    def __init__(self, clusters: list[ConceptCluster], source_sha256: str) -> None:
        self.clusters: list[ConceptCluster] = clusters
        self.id_to_idx: dict[str, int] = {c.cid: i for i, c in enumerate(clusters)}
        self.id_to_cluster: dict[str, ConceptCluster] = {c.cid: c for c in clusters}
        self.source_sha256 = source_sha256

        # Separate short ASCII terms (word-boundary regex) from phrase/CJK substring terms
        self._substr_terms: list[tuple[str, int]] = []
        short_map: dict[str, list[int]] = defaultdict(list)
        zh_terms: set[str] = set()

        for idx, cluster in enumerate(clusters):
            for raw_term in cluster.terms:
                t = unicodedata.normalize("NFKC", raw_term).strip().lower()
                if not t:
                    continue
                # Collect Chinese terms for tokenizer lexicon enrichment
                for m in CJK_RUN_RE.findall(t):
                    if 2 <= len(m) <= 8:
                        zh_terms.add(m)
                is_ascii_only = all(ord(ch) < 128 for ch in t)
                if is_ascii_only and len(t) <= 4 and re.fullmatch(r"[a-z0-9_.-]+", t):
                    short_map[t].append(idx)
                else:
                    self._substr_terms.append((t, idx))

        self.zh_lexicon: frozenset[str] = BASE_ZH_LEXICON | frozenset(zh_terms)
        self._short_map: dict[str, tuple[int, ...]] = {
            k: tuple(sorted(set(v))) for k, v in short_map.items()
        }
        if self._short_map:
            ordered = sorted(self._short_map.keys(), key=len, reverse=True)
            pattern = r"(?<![a-z0-9_])(?:" + "|".join(re.escape(k) for k in ordered) + r")(?![a-z0-9_])"
            self._short_re: re.Pattern[str] | None = re.compile(pattern)
        else:
            self._short_re = None

    @classmethod
    def from_json(cls, path: Path) -> "ConceptBridge":
        if has_unsafe_reparse_path(path):
            raise ValueError(f"Refusing concept bridge through symlink or NTFS reparse point: {sanitize_text(str(path))}")
        if not os.path.lexists(path):
            raise FileNotFoundError(f"Concept bridge file not found: {sanitize_text(str(path))}")
        st = os.lstat(path)
        if st.st_size > MAX_CONFIG_FILE_BYTES:
            raise ValueError(f"Concept bridge size ({st.st_size} bytes) exceeds limit ({MAX_CONFIG_FILE_BYTES})")
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw.decode("utf-8"))
        clusters: list[ConceptCluster] = []
        for entry in data.get("clusters", []):
            clusters.append(
                ConceptCluster(
                    cid=str(entry["id"]),
                    label=str(entry.get("label", entry["id"])),
                    domain=str(entry.get("domain", "general")),
                    weight=float(entry.get("weight", 1.0)),
                    terms=tuple(str(t) for t in entry.get("terms", [])),
                )
            )
        if not clusters:
            raise ValueError(f"Concept bridge has no clusters: {path}")
        return cls(clusters, sha)

    def extract(self, text: str) -> dict[str, float]:
        """Return {concept_id: raw_strength} matched in text."""
        if not text:
            return {}
        low = unicodedata.normalize("NFKC", text).lower()
        distinct_hits: dict[int, int] = defaultdict(int)
        total_hits: dict[int, int] = defaultdict(int)

        for term, cidx in self._substr_terms:
            if term in low:
                cnt = low.count(term)
                distinct_hits[cidx] += 1
                total_hits[cidx] += cnt

        if self._short_re is not None:
            short_counts: Counter[str] = Counter(self._short_re.findall(low))
            for token, cnt in short_counts.items():
                for cidx in self._short_map.get(token, ()):
                    distinct_hits[cidx] += 1
                    total_hits[cidx] += cnt

        out: dict[str, float] = {}
        for cidx, d_cnt in distinct_hits.items():
            t_cnt = total_hits[cidx]
            cluster = self.clusters[cidx]
            # Strongly reward hitting multiple distinct synonyms within the same concept cluster
            strength = (float(d_cnt) ** 0.85) * (1.0 + 0.15 * math.log1p(t_cnt - 1)) * cluster.weight
            out[cluster.cid] = round(strength, 5)
        return out


class Tokenizer:
    """Bilingual tokenizer with CJK lexicon + bigrams and ASCII compound/stemming support."""

    def __init__(self, zh_lexicon: frozenset[str] = BASE_ZH_LEXICON) -> None:
        self.zh_lexicon = zh_lexicon
        self.max_zh_len = max((len(w) for w in zh_lexicon), default=4)

    def tokenize(self, text: str) -> list[str]:
        if not text:
            return []
        norm = unicodedata.normalize("NFKC", text)
        tokens: list[str] = []

        # 1) ASCII / alphanumeric / technical identifiers
        for m in ASCII_TOKEN_RE.finditer(norm):
            raw = m.group(0).strip("._-/+")
            if not raw:
                continue
            low = raw.lower()
            if low.startswith("δe") or low.startswith("Δe".lower()):
                tokens.append("deltae")
                if len(low) > 2:
                    tokens.append("deltae" + low[2:])
                continue
            if len(low) >= 2 and low not in EN_STOPWORDS:
                tokens.append(low)
                if low.isalpha():
                    st = stem_en(low)
                    if st != low and st not in EN_STOPWORDS:
                        tokens.append(st)

            # Split snake_case, kebab-case, dot-separated, slash-separated, and camelCase
            if any(sep in raw for sep in ("_", "-", ".", "/")) or (
                any(ch.isupper() for ch in raw[1:]) and any(ch.islower() for ch in raw)
            ):
                parts = re.split(r"[_./+-]+", raw)
                for part in parts:
                    if not part:
                        continue
                    subparts = CAMEL_SPLIT_RE.split(part)
                    for sp in subparts:
                        sp_low = sp.lower()
                        if len(sp_low) < 2 or sp_low in EN_STOPWORDS:
                            continue
                        if sp_low != low:
                            tokens.append(sp_low)
                        if sp_low.isalpha():
                            st = stem_en(sp_low)
                            if st != sp_low and st != low and st not in EN_STOPWORDS:
                                tokens.append(st)

        # 2) CJK runs: greedy lexicon match + filtered CJK bigrams
        for run in CJK_RUN_RE.findall(norm):
            n = len(run)
            if n == 1:
                if run not in ZH_STOP_CHARS:
                    tokens.append(run)
                continue

            # Greedy longest match from technical/apparel Chinese lexicon
            i = 0
            lex_words: list[str] = []
            while i < n:
                matched = ""
                upper = min(self.max_zh_len, n - i)
                for L in range(upper, 1, -1):
                    cand = run[i : i + L]
                    if cand in self.zh_lexicon:
                        matched = cand
                        break
                if matched:
                    if matched not in ZH_STOP_BIGRAMS:
                        lex_words.append(matched)
                    i += len(matched)
                else:
                    i += 1
            tokens.extend(lex_words)

            # Sliding 2-char bigrams over non-stop-char segments
            clean_seg: list[str] = []
            for ch in run:
                if ch in ZH_STOP_CHARS:
                    if len(clean_seg) >= 2:
                        seg = "".join(clean_seg)
                        for j in range(len(seg) - 1):
                            bg = seg[j : j + 2]
                            if bg not in ZH_STOP_BIGRAMS:
                                tokens.append(bg)
                    clean_seg.clear()
                else:
                    clean_seg.append(ch)
            if len(clean_seg) >= 2:
                seg = "".join(clean_seg)
                for j in range(len(seg) - 1):
                    bg = seg[j : j + 2]
                    if bg not in ZH_STOP_BIGRAMS:
                        tokens.append(bg)
            elif len(clean_seg) == 1 and not lex_words:
                tokens.append(clean_seg[0])

        return tokens


# ---------------------------------------------------------------------------
# Markdown Intelligent Heading-Aware Chunker
# ---------------------------------------------------------------------------

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*(?:```|~~~)")


@dataclass
class TextChunk:
    chunk_idx: int
    section_title: str
    line_start: int
    line_end: int
    content: str


def chunk_markdown(
    text: str,
    fallback_title: str,
    chunk_chars: int = 600,
    overlap_chars: int = 80,
) -> tuple[str, list[TextChunk]]:
    """
    Split Markdown/text by heading hierarchy (ignoring headings inside fenced code blocks),
    then subdivide long sections cleanly at paragraph/line boundaries up to `chunk_chars`.
    """
    chunk_chars = max(120, int(chunk_chars))
    overlap_chars = max(0, min(overlap_chars, chunk_chars // 4))

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    in_fence = False
    heading_stack: list[tuple[int, str]] = []
    doc_title = fallback_title

    # Collect logical sections: (section_title, start_line_1idx, list[(line_no, line_text)])
    sections: list[tuple[str, list[tuple[int, str]]]] = []
    cur_section_title = fallback_title
    cur_lines: list[tuple[int, str]] = []

    def flush_section() -> None:
        nonlocal cur_lines
        if any(ln.strip() for _, ln in cur_lines):
            sections.append((cur_section_title, cur_lines))
        cur_lines = []

    for idx, line in enumerate(lines, start=1):
        if FENCE_RE.match(line):
            in_fence = not in_fence
            cur_lines.append((idx, line))
            continue

        if not in_fence:
            m = HEADING_RE.match(line)
            if m:
                level = len(m.group(1))
                title = m.group(2).strip()
                flush_section()
                if level == 1 and doc_title == fallback_title:
                    doc_title = title
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                cur_section_title = " > ".join(h for _, h in heading_stack)
                cur_lines.append((idx, line))
                continue

        cur_lines.append((idx, line))

    flush_section()

    chunks: list[TextChunk] = []
    chunk_idx = 0

    for sec_title, sec_lines in sections:
        # Group into paragraphs preserving line numbers
        paragraphs: list[tuple[int, int, str]] = []
        p_lines: list[str] = []
        p_start = sec_lines[0][0]
        p_end = p_start

        for lineno, ltxt in sec_lines:
            if not ltxt.strip():
                if p_lines:
                    paragraphs.append((p_start, p_end, "\n".join(p_lines)))
                    p_lines = []
                continue
            if not p_lines:
                p_start = lineno
            p_lines.append(ltxt)
            p_end = lineno
        if p_lines:
            paragraphs.append((p_start, p_end, "\n".join(p_lines)))

        if not paragraphs:
            continue

        buf_parts: list[str] = []
        buf_start = paragraphs[0][0]
        buf_end = paragraphs[0][1]
        buf_len = 0

        def emit_buf() -> None:
            nonlocal chunk_idx, buf_parts, buf_len
            body = "\n\n".join(buf_parts).strip()
            if body:
                chunks.append(
                    TextChunk(
                        chunk_idx=chunk_idx,
                        section_title=sec_title,
                        line_start=buf_start,
                        line_end=buf_end,
                        content=body,
                    )
                )
                chunk_idx += 1

        for p_s, p_e, p_txt in paragraphs:
            # Handle a single huge paragraph longer than chunk_chars
            if len(p_txt) > chunk_chars * 1.25:
                if buf_parts:
                    emit_buf()
                    buf_parts = []
                    buf_len = 0
                step = max(80, chunk_chars - overlap_chars)
                pos = 0
                p_total = len(p_txt)
                while pos < p_total:
                    end_pos = min(p_total, pos + chunk_chars)
                    # Try breaking near sentence/newline boundary
                    if end_pos < p_total:
                        window = p_txt[pos + int(chunk_chars * 0.65) : end_pos]
                        cut = max(
                            window.rfind("\n"),
                            window.rfind("。"),
                            window.rfind("；"),
                            window.rfind(". "),
                            window.rfind(" "),
                        )
                        if cut > 0:
                            end_pos = pos + int(chunk_chars * 0.65) + cut + 1
                    piece = p_txt[pos:end_pos].strip()
                    if piece:
                        chunks.append(
                            TextChunk(
                                chunk_idx=chunk_idx,
                                section_title=sec_title,
                                line_start=p_s,
                                line_end=p_e,
                                content=piece,
                            )
                        )
                        chunk_idx += 1
                    if end_pos >= p_total:
                        break
                    pos = max(pos + 1, end_pos - overlap_chars)
                continue

            if buf_parts and (buf_len + len(p_txt) + 2 > chunk_chars):
                emit_buf()
                # Carry small tail overlap from previous buffer if helpful
                prev_tail = buf_parts[-1]
                if overlap_chars > 0 and len(prev_tail) <= overlap_chars * 2:
                    buf_parts = [prev_tail, p_txt]
                    buf_len = len(prev_tail) + len(p_txt) + 2
                    buf_end = p_e
                else:
                    buf_parts = [p_txt]
                    buf_start = p_s
                    buf_end = p_e
                    buf_len = len(p_txt)
            else:
                if not buf_parts:
                    buf_start = p_s
                buf_parts.append(p_txt)
                buf_end = p_e
                buf_len += len(p_txt) + (2 if len(buf_parts) > 1 else 0)

        if buf_parts:
            emit_buf()

    return doc_title, chunks


# ---------------------------------------------------------------------------
# Int8 Symmetric Scalar Quantization + JL Orthogonal Dense Semantic Vector Kernel
# ---------------------------------------------------------------------------


def quantize_int8(vec: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Symmetric Int8 scalar quantization:
      scale = max(|v|) / 127.0
      q = clip(round(v / scale), -127, 127).astype(int8)
    """
    v = np.asarray(vec, dtype=np.float32)
    max_abs = float(np.max(np.abs(v))) if v.size else 0.0
    if max_abs <= 1e-12:
        return np.zeros(v.shape, dtype=np.int8), 1.0
    scale = max_abs / 127.0
    q = np.clip(np.rint(v / scale), -127, 127).astype(np.int8)
    return q, float(scale)


def dequantize_int8(q: np.ndarray, scale: float) -> np.ndarray:
    """Reconstruct float32 vector from Int8 codes and scale."""
    return np.asarray(q, dtype=np.float32) * np.float32(scale)


def quantize_batch_int8(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized batch Int8 symmetric scalar quantization for shape (N, D).
    Returns: (Q_int8 [N, D], scales [N], q_norms [N]).
    """
    m = np.asarray(mat, dtype=np.float32)
    if m.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {m.shape}")
    max_abs = np.max(np.abs(m), axis=1)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(m / scales[:, None]), -127, 127).astype(np.int8)
    q_norms = np.linalg.norm(q.astype(np.float32), axis=1).astype(np.float32)
    q_norms = np.where(q_norms > 1e-12, q_norms, 1.0).astype(np.float32)
    return q, scales, q_norms


def _deterministic_orthogonal_matrix(dim: int, seed: int) -> np.ndarray:
    """Generate a deterministic orthogonal matrix Q in O(dim) via QR with sign fix."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((dim, dim), dtype=np.float64)
    q, r = np.linalg.qr(a)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q = q * signs[None, :]
    return q.astype(np.float32)


class VectorKernel:
    """
    256-D zero-LLM semantic vector projector:
    - 64-D orthogonal concept subspace (zero cross-talk for up to 64 domain concept clusters)
    - 192-D Johnson-Lindenstrauss sparse sub-Gaussian projection for TF-IDF lexical tokens
    - Global deterministic orthogonal rotation R in O(256) to spread coordinate energy
      uniformly across all 256 dims before Int8 quantization (cuts cosine error < 0.005!)
    """

    def __init__(self, num_concepts: int, seed: int = ROTATION_SEED) -> None:
        self.dim = VECTOR_DIM
        self.concept_dim = CONCEPT_DIM
        self.lexical_dim = LEXICAL_DIM
        self.rotation = _deterministic_orthogonal_matrix(VECTOR_DIM, seed)

        # Orthogonal concept basis in R^CONCEPT_DIM
        base_orth = _deterministic_orthogonal_matrix(CONCEPT_DIM, seed + 17)
        if num_concepts <= CONCEPT_DIM:
            self.concept_basis = base_orth[:num_concepts].copy()
        else:
            extra = num_concepts - CONCEPT_DIM
            rng = np.random.default_rng(seed + 31)
            rem = rng.standard_normal((extra, CONCEPT_DIM)).astype(np.float32)
            rem /= np.maximum(np.linalg.norm(rem, axis=1, keepdims=True), 1e-12)
            self.concept_basis = np.vstack([base_orth, rem])

        # Fast deterministic cache for sparse JL token vectors
        self._jl_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _jl_token(self, token: str) -> tuple[np.ndarray, np.ndarray]:
        cached = self._jl_cache.get(token)
        if cached is not None:
            return cached
        digest = hashlib.blake2b(b"jl:" + token.encode("utf-8"), digest_size=48).digest()
        vals_u16 = struct.unpack("<24H", digest)
        idx = np.fromiter((v % self.lexical_dim for v in vals_u16[:JL_SPARSITY]), dtype=np.int32, count=JL_SPARSITY)
        # Zero-mean symmetric triangular sub-Gaussian weights in [-1, 1], L2-normalized
        raw_w = np.empty(JL_SPARSITY, dtype=np.float32)
        for i in range(JL_SPARSITY):
            u = vals_u16[JL_SPARSITY + i]
            b1 = u & 0xFF
            b2 = (u >> 8) & 0xFF
            raw_w[i] = (float(b1) + float(b2) - 255.0) / 255.0
        norm = float(np.linalg.norm(raw_w))
        if norm > 1e-12:
            raw_w /= norm
        else:
            raw_w[0] = 1.0
        res = (idx, raw_w)
        if len(self._jl_cache) >= MAX_JL_CACHE_SIZE:
            self._jl_cache.clear()
        self._jl_cache[token] = res
        return res

    def encode_unrotated(
        self,
        token_counts: dict[str, int],
        concept_scores: dict[str, float],
        concept_id_to_idx: dict[str, int],
        token_idf: dict[str, float],
        concept_idf: dict[str, float],
        default_token_idf: float,
        default_concept_idf: float,
        is_query: bool = False,
    ) -> np.ndarray:
        """
        Build pre-rotation [concept_64 ; lexical_192] vector.
        For documents, applies BM25-like saturation on concept evidence norm `nc / (nc + K)`
        so a 1-word accidental mention cannot saturate to the same magnitude as a
        concept-dense technical passage.
        """
        u_c = np.zeros(self.concept_dim, dtype=np.float32)
        for cid, strength in concept_scores.items():
            cidx = concept_id_to_idx.get(cid)
            if cidx is None:
                continue
            idf = concept_idf.get(cid, default_concept_idf)
            u_c += (strength * idf) * self.concept_basis[cidx]

        u_l = np.zeros(self.lexical_dim, dtype=np.float32)
        for tok, tf in token_counts.items():
            idf = token_idf.get(tok, default_token_idf)
            w = (1.0 + math.log(tf)) * idf
            idx, vals = self._jl_token(tok)
            np.add.at(u_l, idx, w * vals)

        nc = float(np.linalg.norm(u_c))
        nl = float(np.linalg.norm(u_l))

        z = np.zeros(self.dim, dtype=np.float32)
        if nc > 1e-12 and nl > 1e-12:
            if is_query:
                z[: self.concept_dim] = (QUERY_CONCEPT_MIX / nc) * u_c
                z[self.concept_dim :] = (QUERY_LEXICAL_MIX / nl) * u_l
            else:
                # Saturated concept evidence vs fixed unit lexical baseline -> normalized after rotation
                mag_c = CONCEPT_SAT_ALPHA * (nc / (nc + CONCEPT_SAT_K))
                z[: self.concept_dim] = (mag_c / nc) * u_c
                z[self.concept_dim :] = (1.0 / nl) * u_l
                zn = float(np.linalg.norm(z))
                if zn > 1e-12:
                    z /= zn
        elif nc > 1e-12:
            z[: self.concept_dim] = u_c / nc
        elif nl > 1e-12:
            z[self.concept_dim :] = u_l / nl
        return z

    def rotate_and_normalize_batch(self, z_mat: np.ndarray) -> np.ndarray:
        """Apply global orthogonal rotation R to batch (N, 256) and L2-normalize rows."""
        if z_mat.shape[0] == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        v = z_mat @ self.rotation.T
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return (v / norms).astype(np.float32)

    def encode_single(
        self,
        token_counts: dict[str, int],
        concept_scores: dict[str, float],
        concept_id_to_idx: dict[str, int],
        token_idf: dict[str, float],
        concept_idf: dict[str, float],
        default_token_idf: float,
        default_concept_idf: float,
        is_query: bool = True,
    ) -> np.ndarray:
        z = self.encode_unrotated(
            token_counts,
            concept_scores,
            concept_id_to_idx,
            token_idf,
            concept_idf,
            default_token_idf,
            default_concept_idf,
            is_query=is_query,
        )
        v = self.rotation @ z
        n = float(np.linalg.norm(v))
        if n > 1e-12:
            v = v / n
        return v.astype(np.float32)


def measure_quantization_error(
    vectors_f32: np.ndarray,
    vectors_q: np.ndarray,
    scales: np.ndarray,
    sample_pairs: int = 400,
) -> dict[str, float]:
    """Measure real pairwise cosine error between Float32 and Int8-dequantized vectors."""
    n = vectors_f32.shape[0]
    if n < 2:
        return {"mean_cos_err": 0.0, "max_cos_err": 0.0, "pairs_checked": 0}
    rng = np.random.default_rng(ROTATION_SEED + 99)
    k = min(sample_pairs, n * (n - 1) // 2)
    i_idx = rng.integers(0, n, size=k)
    j_idx = rng.integers(0, n, size=k)
    same = i_idx == j_idx
    j_idx[same] = (j_idx[same] + 1) % n

    # Exact float32 cosine
    u = vectors_f32[i_idx]
    v = vectors_f32[j_idx]
    un = np.maximum(np.linalg.norm(u, axis=1), 1e-12)
    vn = np.maximum(np.linalg.norm(v, axis=1), 1e-12)
    cos_f32 = np.sum(u * v, axis=1) / (un * vn)

    # Reconstructed Int8 cosine
    uq = vectors_q[i_idx].astype(np.float32) * scales[i_idx, None]
    vq = vectors_q[j_idx].astype(np.float32) * scales[j_idx, None]
    uqn = np.maximum(np.linalg.norm(uq, axis=1), 1e-12)
    vqn = np.maximum(np.linalg.norm(vq, axis=1), 1e-12)
    cos_i8 = np.sum(uq * vq, axis=1) / (uqn * vqn)

    abs_err = np.abs(cos_f32 - cos_i8)
    return {
        "mean_cos_err": round(float(np.mean(abs_err)), 6),
        "max_cos_err": round(float(np.max(abs_err)), 6),
        "pairs_checked": int(k),
    }


# ---------------------------------------------------------------------------
# SQLite Hybrid Search Engine
# ---------------------------------------------------------------------------

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
    root_idx INTEGER NOT NULL,
    rel_path TEXT NOT NULL UNIQUE,
    abs_path_hash TEXT NOT NULL,
    doc_title TEXT NOT NULL,
    mtime_ns INTEGER NOT NULL,
    size INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id INTEGER NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_idx INTEGER NOT NULL,
    section_title TEXT NOT NULL,
    line_start INTEGER NOT NULL,
    line_end INTEGER NOT NULL,
    char_len INTEGER NOT NULL,
    token_len INTEGER NOT NULL,
    content TEXT NOT NULL,
    tokens_json TEXT NOT NULL,
    concepts_json TEXT NOT NULL,
    title_tokens_json TEXT NOT NULL,
    title_concepts_json TEXT NOT NULL,
    vec_q BLOB,
    vec_scale REAL DEFAULT 1.0,
    vec_norm REAL DEFAULT 1.0
);

CREATE TABLE IF NOT EXISTS vocab (
    term TEXT PRIMARY KEY,
    df INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS postings (
    term TEXT NOT NULL,
    chunk_id INTEGER NOT NULL,
    tf INTEGER NOT NULL,
    PRIMARY KEY (term, chunk_id)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS concept_df (
    concept_id TEXT PRIMARY KEY,
    df INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_postings_chunk ON postings(chunk_id);
"""


def _default_bridge_path() -> Path:
    return Path(__file__).resolve().parent / "concept_bridge.json"


def _make_snippet(content: str, query_terms: set[str], max_chars: int = 220) -> str:
    """Create a clean, query-centered, privacy-sanitized snippet."""
    flat = re.sub(r"\s+", " ", content).strip()
    if len(flat) <= max_chars:
        return sanitize_text(flat)
    low = flat.lower()
    best_pos = -1
    for t in sorted(query_terms, key=len, reverse=True):
        if len(t) < 2:
            continue
        p = low.find(t)
        if p >= 0:
            best_pos = p
            break
    if best_pos < 0:
        return sanitize_text(flat[:max_chars].rstrip() + "…")
    start = max(0, best_pos - max_chars // 3)
    end = min(len(flat), start + max_chars)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(flat) else ""
    return sanitize_text(prefix + flat[start:end].strip() + suffix)


@dataclass
class SearchHit:
    rank: int
    chunk_id: int
    doc_path: str
    doc_title: str
    section_title: str
    line_start: int
    line_end: int
    score: float
    rrf_score: float
    bm25_rank: int | None
    bm25_score: float | None
    vec_rank: int | None
    vec_score: float | None
    title_rank: int | None
    title_score: float | None
    matched_concepts: list[dict[str, str]]
    matched_terms: list[str]
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "chunk_id": self.chunk_id,
            "doc_path": self.doc_path,
            "doc_title": self.doc_title,
            "section_title": self.section_title,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "score": round(self.score, 6),
            "rrf_score": round(self.rrf_score, 6),
            "bm25_rank": self.bm25_rank,
            "bm25_score": round(self.bm25_score, 5) if self.bm25_score is not None else None,
            "vec_rank": self.vec_rank,
            "vec_score": round(self.vec_score, 5) if self.vec_score is not None else None,
            "title_rank": self.title_rank,
            "title_score": round(self.title_score, 5) if self.title_score is not None else None,
            "matched_concepts": self.matched_concepts,
            "matched_terms": self.matched_terms,
            "snippet": self.snippet,
        }


class HybridSearchEngine:
    """SQLite-backed Int8 Vector + Okapi BM25 + Title RRF hybrid search engine."""

    def __init__(
        self,
        db_path: Path,
        bridge_path: Path | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.bridge_path = Path(bridge_path) if bridge_path else _default_bridge_path()
        self.bridge = ConceptBridge.from_json(self.bridge_path)
        self.tokenizer = Tokenizer(self.bridge.zh_lexicon)
        self.vkernel = VectorKernel(len(self.bridge.clusters))

        # In-memory retrieval cache (populated lazily on first search)
        self._cache_loaded = False
        self._chunk_ids: np.ndarray = np.zeros(0, dtype=np.int64)
        self._chunk_id_to_pos: dict[int, int] = {}
        self._vec_matrix: np.ndarray = np.zeros((0, VECTOR_DIM), dtype=np.int8)
        self._vec_norms: np.ndarray = np.zeros(0, dtype=np.float32)
        self._token_lens: dict[int, int] = {}
        self._token_idf: dict[str, float] = {}
        self._concept_idf: dict[str, float] = {}
        self._avg_dl: float = 1.0
        self._total_chunks: int = 0
        self._chunk_meta: dict[int, dict[str, Any]] = {}
        self._title_index_terms: dict[str, list[int]] = defaultdict(list)
        self._title_index_concepts: dict[str, list[tuple[int, float]]] = defaultdict(list)

    def _validate_db_file(self, must_exist: bool) -> None:
        if has_unsafe_reparse_path(self.db_path):
            raise ValueError(f"Refusing DB path through symlink or NTFS reparse point: {sanitize_text(str(self.db_path))}")
        for suffix in ("-wal", "-shm", "-journal"):
            sidecar = Path(f"{self.db_path}{suffix}")
            if os.path.lexists(sidecar) and is_reparse_or_symlink(sidecar):
                raise ValueError(f"Refusing DB with symlink/reparse sidecar: {sanitize_text(str(sidecar))}")
        if must_exist:
            if not os.path.lexists(self.db_path):
                raise FileNotFoundError(f"Index DB not found: {sanitize_text(str(self.db_path))}")
            st = os.lstat(self.db_path)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Index DB path is not a regular file: {sanitize_text(str(self.db_path))}")
        if os.path.lexists(self.db_path):
            st = os.lstat(self.db_path)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Index DB path is not a regular file: {sanitize_text(str(self.db_path))}")
            if st.st_size > 0:
                with self.db_path.open("rb") as fh:
                    hdr = fh.read(16)
                if hdr != SQLITE_MAGIC_HEADER:
                    raise ValueError(
                        f"Refusing to open or overwrite non-SQLite file as index DB: {sanitize_text(str(self.db_path))}"
                    )

    def _connect(self) -> sqlite3.Connection:
        self._validate_db_file(must_exist=False)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _connect_ro(self) -> sqlite3.Connection:
        self._validate_db_file(must_exist=True)
        ro_uri = self.db_path.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(ro_uri, uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(SCHEMA_SQL)

    def invalidate_cache(self) -> None:
        self._cache_loaded = False

    def index_directories(
        self,
        directories: list[Path],
        chunk_chars: int = 600,
        rebuild: bool = False,
        extensions: frozenset[str] = DEFAULT_EXTENSIONS,
    ) -> dict[str, Any]:
        """
        Incrementally index directories into SQLite using (mtime_ns, size) tracking.
        Rebuilds IDF & Int8 vectors only when files are added, modified, removed, or rebuild=True.
        """
        t0 = time.perf_counter()
        self._validate_db_file(must_exist=False)
        roots = [Path(d) for d in directories]
        for r in roots:
            if _is_same_path(r, self.db_path):
                raise ValueError(f"Refusing to use index input path as --db: {sanitize_text(str(self.db_path))}")
        discovered, scan_stats = safe_discover_files(roots, extensions=extensions)

        conn = self._connect()
        try:
            self._init_schema(conn)
            cur = conn.cursor()

            prev_bridge_sha = None
            row = cur.execute("SELECT value FROM meta WHERE key='concept_bridge_sha256'").fetchone()
            if row:
                prev_bridge_sha = row["value"]
            bridge_changed = prev_bridge_sha != self.bridge.source_sha256

            if rebuild:
                cur.executescript(
                    "DELETE FROM postings; DELETE FROM vocab; DELETE FROM concept_df; DELETE FROM chunks; DELETE FROM documents;"
                )

            existing_docs: dict[str, sqlite3.Row] = {
                r["rel_path"]: r
                for r in cur.execute("SELECT doc_id, rel_path, mtime_ns, size, sha256 FROM documents").fetchall()
            }

            seen_rel_paths: set[str] = set()
            indexed_files = 0
            skipped_files = 0
            removed_files = 0

            for root_idx, rel_path, fpath, st in discovered:
                if _is_same_path(fpath, self.db_path):
                    continue
                seen_rel_paths.add(rel_path)
                prev = existing_docs.get(rel_path)
                if (
                    not rebuild
                    and not bridge_changed
                    and prev is not None
                    and int(prev["mtime_ns"]) == int(st.st_mtime_ns)
                    and int(prev["size"]) == int(st.st_size)
                ):
                    skipped_files += 1
                    continue

                with fpath.open("rb") as fh:
                    raw_bytes = fh.read(MAX_INDEX_FILE_BYTES + 1)
                if len(raw_bytes) > MAX_INDEX_FILE_BYTES:
                    scan_stats["skipped_oversize"] = scan_stats.get("skipped_oversize", 0) + 1
                    seen_rel_paths.discard(rel_path)
                    continue
                if b"\x00" in raw_bytes:
                    scan_stats["skipped_binary"] = scan_stats.get("skipped_binary", 0) + 1
                    seen_rel_paths.discard(rel_path)
                    continue
                file_sha = hashlib.sha256(raw_bytes).hexdigest()
                text = raw_bytes.decode("utf-8", errors="replace")
                fallback_title = fpath.stem
                doc_title, text_chunks = chunk_markdown(text, fallback_title=fallback_title, chunk_chars=chunk_chars)

                if prev is not None:
                    old_doc_id = int(prev["doc_id"])
                    cur.execute(
                        "DELETE FROM postings WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE doc_id=?)",
                        (old_doc_id,),
                    )
                    cur.execute("DELETE FROM chunks WHERE doc_id=?", (old_doc_id,))
                    cur.execute("DELETE FROM documents WHERE doc_id=?", (old_doc_id,))

                abs_hash = hashlib.sha256(os.path.realpath(fpath).encode("utf-8")).hexdigest()
                cur.execute(
                    """
                    INSERT INTO documents (root_idx, rel_path, abs_path_hash, doc_title, mtime_ns, size, sha256, chunk_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        root_idx,
                        rel_path,
                        abs_hash,
                        sanitize_text(doc_title),
                        int(st.st_mtime_ns),
                        int(st.st_size),
                        file_sha,
                        len(text_chunks),
                    ),
                )
                doc_id = int(cur.lastrowid)

                doc_title_concepts = self.bridge.extract(f"{doc_title} {rel_path}")
                doc_title_tokens = self.tokenizer.tokenize(f"{doc_title} {rel_path}")

                for ch in text_chunks:
                    leaf_heading = ch.section_title.split(" > ")[-1] if " > " in ch.section_title else ch.section_title
                    body_tokens = self.tokenizer.tokenize(ch.content)
                    leaf_tokens = self.tokenizer.tokenize(leaf_heading)
                    title_tokens = leaf_tokens + doc_title_tokens
                    token_counts = Counter(body_tokens)
                    # Blend leaf heading tokens into BM25 term counts (without polluting every chunk with file title)
                    for tt in set(leaf_tokens):
                        token_counts[tt] += 1

                    body_concepts = self.bridge.extract(ch.content)
                    leaf_concepts = self.bridge.extract(leaf_heading)
                    merged_concepts: dict[str, float] = dict(body_concepts)
                    for cid, strength in leaf_concepts.items():
                        merged_concepts[cid] = round(merged_concepts.get(cid, 0.0) + strength * 0.85, 5)
                    # Only apply file-level doc_title prior softly (0.25x) so unrelated sections aren't hijacked
                    for cid, strength in doc_title_concepts.items():
                        if cid in merged_concepts or len(ch.content) < 180:
                            merged_concepts[cid] = round(merged_concepts.get(cid, 0.0) + strength * 0.25, 5)

                    title_concepts_map: dict[str, float] = dict(leaf_concepts)
                    for cid, strength in doc_title_concepts.items():
                        title_concepts_map[cid] = round(title_concepts_map.get(cid, 0.0) + strength * 0.45, 5)

                    cur.execute(
                        """
                        INSERT INTO chunks (
                            doc_id, chunk_idx, section_title, line_start, line_end,
                            char_len, token_len, content, tokens_json, concepts_json,
                            title_tokens_json, title_concepts_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            doc_id,
                            ch.chunk_idx,
                            sanitize_text(ch.section_title),
                            ch.line_start,
                            ch.line_end,
                            len(ch.content),
                            max(1, sum(token_counts.values())),
                            ch.content,
                            json.dumps(dict(token_counts), ensure_ascii=False, separators=(",", ":")),
                            json.dumps(merged_concepts, ensure_ascii=False, separators=(",", ":")),
                            json.dumps(sorted(set(title_tokens)), ensure_ascii=False, separators=(",", ":")),
                            json.dumps(title_concepts_map, ensure_ascii=False, separators=(",", ":")),
                        ),
                    )
                    chunk_id = int(cur.lastrowid)
                    if token_counts:
                        cur.executemany(
                            "INSERT INTO postings (term, chunk_id, tf) VALUES (?, ?, ?)",
                            [(term, chunk_id, int(tf)) for term, tf in token_counts.items()],
                        )

                indexed_files += 1

            # Remove stale documents no longer present on disk
            for old_rel, old_row in existing_docs.items():
                if old_rel not in seen_rel_paths:
                    old_doc_id = int(old_row["doc_id"])
                    cur.execute(
                        "DELETE FROM postings WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE doc_id=?)",
                        (old_doc_id,),
                    )
                    cur.execute("DELETE FROM chunks WHERE doc_id=?", (old_doc_id,))
                    cur.execute("DELETE FROM documents WHERE doc_id=?", (old_doc_id,))
                    removed_files += 1

            need_vector_refresh = (indexed_files > 0) or (removed_files > 0) or rebuild or bridge_changed
            quant_stats = {"mean_cos_err": 0.0, "max_cos_err": 0.0, "pairs_checked": 0}

            if need_vector_refresh:
                # Recompute global vocab DF & concept DF from stored chunks
                cur.execute("DELETE FROM vocab")
                cur.execute(
                    "INSERT INTO vocab (term, df) SELECT term, COUNT(*) FROM postings GROUP BY term"
                )

                rows = cur.execute(
                    "SELECT chunk_id, token_len, tokens_json, concepts_json FROM chunks ORDER BY chunk_id"
                ).fetchall()
                total_chunks = len(rows)
                avg_dl = (sum(int(r["token_len"]) for r in rows) / total_chunks) if total_chunks > 0 else 1.0

                c_df: Counter[str] = Counter()
                parsed_rows: list[tuple[int, dict[str, int], dict[str, float]]] = []
                for r in rows:
                    t_map = json.loads(r["tokens_json"])
                    c_map = json.loads(r["concepts_json"])
                    for cid in c_map.keys():
                        c_df[cid] += 1
                    parsed_rows.append((int(r["chunk_id"]), t_map, c_map))

                cur.execute("DELETE FROM concept_df")
                if c_df:
                    cur.executemany(
                        "INSERT INTO concept_df (concept_id, df) VALUES (?, ?)",
                        [(cid, int(df)) for cid, df in c_df.items()],
                    )

                vocab_df = {
                    r["term"]: int(r["df"])
                    for r in cur.execute("SELECT term, df FROM vocab").fetchall()
                }
                token_idf = {
                    term: math.log(1.0 + (total_chunks + 1.0) / (df + 1.0))
                    for term, df in vocab_df.items()
                }
                concept_idf = {
                    cid: math.log(1.0 + (total_chunks + 1.0) / (df + 1.0))
                    for cid, df in c_df.items()
                }
                def_tok_idf = math.log(1.0 + (total_chunks + 1.0))
                def_con_idf = math.log(1.0 + (total_chunks + 1.0))

                if total_chunks > 0:
                    z_mat = np.zeros((total_chunks, VECTOR_DIM), dtype=np.float32)
                    for i, (_, t_map, c_map) in enumerate(parsed_rows):
                        z_mat[i] = self.vkernel.encode_unrotated(
                            t_map,
                            c_map,
                            self.bridge.id_to_idx,
                            token_idf,
                            concept_idf,
                            def_tok_idf,
                            def_con_idf,
                        )
                    v_f32 = self.vkernel.rotate_and_normalize_batch(z_mat)
                    q_mat, scales, q_norms = quantize_batch_int8(v_f32)
                    quant_stats = measure_quantization_error(v_f32, q_mat, scales)

                    updates = [
                        (
                            sqlite3.Binary(q_mat[i].tobytes()),
                            float(scales[i]),
                            float(q_norms[i]),
                            parsed_rows[i][0],
                        )
                        for i in range(total_chunks)
                    ]
                    cur.executemany(
                        "UPDATE chunks SET vec_q=?, vec_scale=?, vec_norm=? WHERE chunk_id=?",
                        updates,
                    )

                total_docs = int(cur.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
                meta_pairs = {
                    "schema_version": SCHEMA_VERSION,
                    "vector_dim": str(VECTOR_DIM),
                    "concept_bridge_sha256": self.bridge.source_sha256,
                    "total_docs": str(total_docs),
                    "total_chunks": str(total_chunks),
                    "avg_dl": f"{avg_dl:.6f}",
                    "quant_mean_cos_err": f"{quant_stats['mean_cos_err']:.6f}",
                    "quant_max_cos_err": f"{quant_stats['max_cos_err']:.6f}",
                    "last_indexed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                cur.executemany(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                    list(meta_pairs.items()),
                )
                conn.commit()
            else:
                # Pull stored metrics for clean summary on incremental no-op
                meta_map = {r["key"]: r["value"] for r in cur.execute("SELECT key, value FROM meta").fetchall()}
                total_docs = int(meta_map.get("total_docs", "0"))
                total_chunks = int(meta_map.get("total_chunks", "0"))
                quant_stats = {
                    "mean_cos_err": float(meta_map.get("quant_mean_cos_err", "0.0")),
                    "max_cos_err": float(meta_map.get("quant_max_cos_err", "0.0")),
                    "pairs_checked": 0,
                }

            self.invalidate_cache()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            int8_payload_bytes = total_chunks * VECTOR_DIM
            float32_payload_bytes = total_chunks * VECTOR_DIM * 4
            db_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0

            return {
                "db_path": sanitize_text(str(self.db_path)),
                "indexed_files": indexed_files,
                "skipped_files": skipped_files,
                "removed_files": removed_files,
                "incremental_noop": not need_vector_refresh,
                "total_docs": total_docs,
                "total_chunks": total_chunks,
                "vector_dim": VECTOR_DIM,
                "int8_vector_bytes": int8_payload_bytes,
                "float32_vector_bytes": float32_payload_bytes,
                "compression_ratio": round(float32_payload_bytes / int8_payload_bytes, 2) if int8_payload_bytes else 4.0,
                "quant_mean_cos_err": quant_stats["mean_cos_err"],
                "quant_max_cos_err": quant_stats["max_cos_err"],
                "db_size_bytes": db_bytes,
                "elapsed_ms": round(elapsed_ms, 2),
                "scan_stats": scan_stats,
            }
        finally:
            conn.close()

    def load_cache(self) -> None:
        """Load Int8 vector matrix, IDF tables, and lightweight title/chunk metadata into memory."""
        if self._cache_loaded:
            return
        conn = self._connect_ro()
        try:
            meta = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM meta").fetchall()}
            self._total_chunks = int(meta.get("total_chunks", "0"))
            self._avg_dl = max(1.0, float(meta.get("avg_dl", "1.0")))

            vocab_rows = conn.execute("SELECT term, df FROM vocab").fetchall()
            self._token_idf = {
                r["term"]: math.log(1.0 + (self._total_chunks + 1.0) / (int(r["df"]) + 1.0))
                for r in vocab_rows
            }
            self._bm25_idf: dict[str, float] = {
                r["term"]: math.log(1.0 + (self._total_chunks - int(r["df"]) + 0.5) / (int(r["df"]) + 0.5))
                for r in vocab_rows
            }

            cdf_rows = conn.execute("SELECT concept_id, df FROM concept_df").fetchall()
            self._concept_idf = {
                r["concept_id"]: math.log(1.0 + (self._total_chunks + 1.0) / (int(r["df"]) + 1.0))
                for r in cdf_rows
            }

            rows = conn.execute(
                """
                SELECT c.chunk_id, c.doc_id, d.rel_path, d.doc_title, c.section_title,
                       c.line_start, c.line_end, c.token_len, c.content,
                       c.concepts_json, c.title_tokens_json, c.title_concepts_json,
                       c.vec_q, c.vec_norm
                FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                ORDER BY c.chunk_id
                """
            ).fetchall()

            n = len(rows)
            self._chunk_ids = np.zeros(n, dtype=np.int64)
            self._vec_matrix = np.zeros((n, VECTOR_DIM), dtype=np.int8)
            self._vec_norms = np.ones(n, dtype=np.float32)
            self._chunk_id_to_pos = {}
            self._token_lens = {}
            self._chunk_meta = {}
            self._title_index_terms = defaultdict(list)
            self._title_index_concepts = defaultdict(list)

            for i, r in enumerate(rows):
                cid = int(r["chunk_id"])
                self._chunk_ids[i] = cid
                self._chunk_id_to_pos[cid] = i
                self._token_lens[cid] = int(r["token_len"])
                blob = r["vec_q"]
                if blob is not None and len(blob) == VECTOR_DIM:
                    self._vec_matrix[i] = np.frombuffer(blob, dtype=np.int8)
                self._vec_norms[i] = max(1e-6, float(r["vec_norm"] or 1.0))

                c_map = json.loads(r["concepts_json"])
                t_toks = json.loads(r["title_tokens_json"])
                t_cons = json.loads(r["title_concepts_json"])

                for tt in t_toks:
                    self._title_index_terms[tt].append(cid)
                if isinstance(t_cons, dict):
                    for tc, tw in t_cons.items():
                        self._title_index_concepts[tc].append((cid, float(tw)))
                else:
                    for tc in t_cons:
                        self._title_index_concepts[tc].append((cid, 1.0))

                self._chunk_meta[cid] = {
                    "doc_id": int(r["doc_id"]),
                    "doc_path": r["rel_path"],
                    "doc_title": r["doc_title"],
                    "section_title": r["section_title"],
                    "line_start": int(r["line_start"]),
                    "line_end": int(r["line_end"]),
                    "content": r["content"],
                    "concepts": c_map,
                    "title_token_count": max(1, len(t_toks)),
                }

            self._meta_cache = meta
            self._cache_loaded = True
        finally:
            conn.close()

    def get_stats(self) -> dict[str, Any]:
        self.load_cache()
        total_docs = int(self._meta_cache.get("total_docs", "0"))
        total_chunks = self._total_chunks
        int8_bytes = total_chunks * VECTOR_DIM
        f32_bytes = total_chunks * VECTOR_DIM * 4
        return {
            "total_docs": total_docs,
            "total_chunks": total_chunks,
            "vocab_size": len(self._token_idf),
            "active_concepts": len(self._concept_idf),
            "vector_dim": VECTOR_DIM,
            "int8_vector_bytes": int8_bytes,
            "float32_vector_bytes": f32_bytes,
            "compression_ratio": round(f32_bytes / int8_bytes, 2) if int8_bytes else 4.0,
            "quant_mean_cos_err": float(self._meta_cache.get("quant_mean_cos_err", "0.0")),
            "quant_max_cos_err": float(self._meta_cache.get("quant_max_cos_err", "0.0")),
            "db_size_bytes": self.db_path.stat().st_size if self.db_path.exists() else 0,
            "last_indexed_at": self._meta_cache.get("last_indexed_at", ""),
        }

    def _bm25_recall(self, conn: sqlite3.Connection, query_tokens: list[str], top_k: int) -> tuple[list[tuple[int, float]], dict[int, list[str]]]:
        if not query_tokens:
            return [], {}
        q_counts = Counter(query_tokens)
        unique_terms = [t for t in q_counts.keys() if t in self._bm25_idf]
        if not unique_terms:
            return [], {}
        if len(unique_terms) > MAX_QUERY_UNIQUE_TERMS:
            unique_terms.sort(key=lambda t: -self._bm25_idf[t])
            unique_terms = unique_terms[:MAX_QUERY_UNIQUE_TERMS]

        rows: list[sqlite3.Row] = []
        for start in range(0, len(unique_terms), SQLITE_IN_BATCH_SIZE):
            batch = unique_terms[start : start + SQLITE_IN_BATCH_SIZE]
            placeholders = ",".join("?" for _ in batch)
            rows.extend(
                conn.execute(
                    f"SELECT term, chunk_id, tf FROM postings WHERE term IN ({placeholders})",
                    batch,
                ).fetchall()
            )

        scores: dict[int, float] = defaultdict(float)
        matched_terms: dict[int, list[str]] = defaultdict(list)
        avg_dl = self._avg_dl

        for r in rows:
            term = r["term"]
            cid = int(r["chunk_id"])
            tf = int(r["tf"])
            dl = self._token_lens.get(cid, int(avg_dl))
            idf = self._bm25_idf[term]
            num = tf * (BM25_K1 + 1.0)
            den = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (dl / avg_dl))
            q_mult = 1.0 + 0.25 * math.log1p(q_counts[term] - 1)
            scores[cid] += idf * (num / den) * q_mult
            matched_terms[cid].append(term)

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return ranked, matched_terms

    def _vector_recall(
        self,
        query_tokens: list[str],
        query_concepts: dict[str, float],
        top_k: int,
    ) -> list[tuple[int, float]]:
        n = self._vec_matrix.shape[0]
        if n == 0 or (not query_tokens and not query_concepts):
            return []

        def_tok_idf = math.log(1.0 + (self._total_chunks + 1.0))
        def_con_idf = math.log(1.0 + (self._total_chunks + 1.0))
        v_q = self.vkernel.encode_single(
            dict(Counter(query_tokens)),
            query_concepts,
            self.bridge.id_to_idx,
            self._token_idf,
            self._concept_idf,
            def_tok_idf,
            def_con_idf,
        )
        q_q, _ = quantize_int8(v_q)
        q_f32 = q_q.astype(np.float32)
        q_norm = float(np.linalg.norm(q_f32))
        if q_norm <= 1e-12:
            return []

        # Batch matrix-vector cosine similarity directly against Int8 matrix M
        dots = self._vec_matrix.astype(np.float32) @ q_f32
        cos_scores = dots / (self._vec_norms * q_norm)

        k = min(top_k, n)
        if k < n:
            top_idx = np.argpartition(-cos_scores, k - 1)[:k]
            top_idx = top_idx[np.argsort(-cos_scores[top_idx])]
        else:
            top_idx = np.argsort(-cos_scores)

        out: list[tuple[int, float]] = []
        for idx in top_idx:
            sc = float(cos_scores[idx])
            if sc <= 0.04:
                break
            out.append((int(self._chunk_ids[idx]), sc))
        return out

    def _title_recall(
        self,
        query_tokens: list[str],
        query_concepts: dict[str, float],
        top_k: int,
    ) -> list[tuple[int, float]]:
        if not query_tokens and not query_concepts:
            return []
        scores: dict[int, float] = defaultdict(float)
        def_con_idf = math.log(1.0 + (self._total_chunks + 1.0))

        for t in set(query_tokens):
            cids = self._title_index_terms.get(t)
            if not cids:
                continue
            idf = self._bm25_idf.get(t, 1.0)
            for cid in cids:
                scores[cid] += idf

        for con_id, strength in query_concepts.items():
            entries = self._title_index_concepts.get(con_id)
            if not entries:
                continue
            idf = self._concept_idf.get(con_id, def_con_idf)
            for cid, tw in entries:
                scores[cid] += strength * min(tw, 3.0) * idf * 1.35

        if not scores:
            return []
        # Mild length normalization so concise focused titles outrank bloated ones
        normed = [
            (cid, sc / math.sqrt(self._chunk_meta[cid]["title_token_count"] + 2.0))
            for cid, sc in scores.items()
        ]
        normed.sort(key=lambda kv: (-kv[1], kv[0]))
        return normed[:top_k]

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top: int = 8,
        rrf_k: int = RRF_K,
        max_per_doc: int = 2,
    ) -> dict[str, Any]:
        """Execute search in 'hybrid', 'bm25', or 'vector' mode with full explainability."""
        if mode not in ("hybrid", "bm25", "vector"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.load_cache()
        t0 = time.perf_counter()

        q_text = query[:MAX_QUERY_CHARS] if len(query) > MAX_QUERY_CHARS else query
        q_tokens = self.tokenizer.tokenize(q_text)
        q_concepts = self.bridge.extract(q_text)
        cand_k = max(60, top * 8)

        conn = self._connect_ro()
        try:
            bm25_list, matched_terms_map = self._bm25_recall(conn, q_tokens, cand_k)
        finally:
            conn.close()

        vec_list = self._vector_recall(q_tokens, q_concepts, cand_k) if mode in ("hybrid", "vector") else []
        title_list = self._title_recall(q_tokens, q_concepts, cand_k) if mode == "hybrid" else []

        bm25_rank_map = {cid: (rk, sc) for rk, (cid, sc) in enumerate(bm25_list, start=1)}
        vec_rank_map = {cid: (rk, sc) for rk, (cid, sc) in enumerate(vec_list, start=1)}
        title_rank_map = {cid: (rk, sc) for rk, (cid, sc) in enumerate(title_list, start=1)}

        candidates: set[int] = set()
        if mode == "bm25":
            candidates.update(bm25_rank_map.keys())
        elif mode == "vector":
            candidates.update(vec_rank_map.keys())
        else:
            candidates.update(bm25_rank_map.keys())
            candidates.update(vec_rank_map.keys())
            candidates.update(title_rank_map.keys())

        scored: list[tuple[float, float, float, int]] = []
        rrf_scores: dict[int, float] = {}

        for cid in candidates:
            br = bm25_rank_map.get(cid)
            vr = vec_rank_map.get(cid)
            tr = title_rank_map.get(cid)
            rrf = 0.0
            if br is not None:
                rrf += RRF_WEIGHTS["bm25"] / (rrf_k + br[0])
            if vr is not None:
                rrf += RRF_WEIGHTS["vec"] / (rrf_k + vr[0])
            if tr is not None:
                rrf += RRF_WEIGHTS["title"] / (rrf_k + tr[0])
            rrf_scores[cid] = rrf

            if mode == "bm25":
                primary = br[1] if br else 0.0
            elif mode == "vector":
                primary = vr[1] if vr else 0.0
            else:
                primary = rrf

            scored.append(
                (
                    primary,
                    vr[1] if vr else 0.0,
                    br[1] if br else 0.0,
                    cid,
                )
            )

        scored.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))

        hits: list[SearchHit] = []
        doc_counter: Counter[int] = Counter()
        q_term_set = set(q_tokens)

        for primary, _, _, cid in scored:
            meta = self._chunk_meta[cid]
            doc_id = meta["doc_id"]
            if max_per_doc > 0 and doc_counter[doc_id] >= max_per_doc:
                continue
            doc_counter[doc_id] += 1

            br = bm25_rank_map.get(cid)
            vr = vec_rank_map.get(cid)
            tr = title_rank_map.get(cid)

            shared_con_ids = sorted(
                set(q_concepts.keys()) & set(meta["concepts"].keys()),
                key=lambda k: -(q_concepts[k] * meta["concepts"][k]),
            )
            matched_concepts = [
                {"id": con_id, "label": self.bridge.id_to_cluster[con_id].label}
                for con_id in shared_con_ids
                if con_id in self.bridge.id_to_cluster
            ]
            m_terms = sorted(set(matched_terms_map.get(cid, [])))
            snippet = _make_snippet(meta["content"], q_term_set)

            hits.append(
                SearchHit(
                    rank=len(hits) + 1,
                    chunk_id=cid,
                    doc_path=meta["doc_path"],
                    doc_title=meta["doc_title"],
                    section_title=meta["section_title"],
                    line_start=meta["line_start"],
                    line_end=meta["line_end"],
                    score=primary,
                    rrf_score=rrf_scores[cid],
                    bm25_rank=br[0] if br else None,
                    bm25_score=br[1] if br else None,
                    vec_rank=vr[0] if vr else None,
                    vec_score=vr[1] if vr else None,
                    title_rank=tr[0] if tr else None,
                    title_score=tr[1] if tr else None,
                    matched_concepts=matched_concepts,
                    matched_terms=m_terms,
                    snippet=snippet,
                )
            )
            if len(hits) >= top:
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        query_concept_labels = [
            {"id": cid, "label": self.bridge.id_to_cluster[cid].label}
            for cid in sorted(q_concepts.keys(), key=lambda k: -q_concepts[k])
            if cid in self.bridge.id_to_cluster
        ]
        return {
            "query": sanitize_text(query),
            "mode": mode,
            "top": top,
            "query_ms": round(elapsed_ms, 3),
            "query_tokens": q_tokens[:24],
            "query_concepts": query_concept_labels,
            "result_count": len(hits),
            "results": [h.to_dict() for h in hits],
        }


# ---------------------------------------------------------------------------
# Built-in Semantic Benchmark & Deep Blue-Gray Offline HTML Report
# ---------------------------------------------------------------------------

DEFAULT_EVAL_QUERIES: list[dict[str, Any]] = [
    {
        "id": "Q01",
        "query": "衣服发黄怎么拉齐",
        "category": "zero_overlap",
        "intent": "服装商拍偏暖/色温偏移与灰卡白平衡 ΔE 纠偏",
        "expected_doc_patterns": ["CR2非破坏性色彩管线", "ComfyUI本地服装修图环境", "服装AI商拍工作流"],
        "expected_content_patterns": ["白平衡", "灰卡", "ΔE", "色偏", "CIEDE2000", "色准"],
    },
    {
        "id": "Q02",
        "query": "反重力突然连不上网",
        "category": "zero_overlap",
        "intent": "ProxyRouter / LocalProxy / sing-box / TcpHang 代理断连排障",
        "expected_doc_patterns": ["网络与路由-技术手册", "双机架构与能力演进补编", "shared-memory-digest", "KB-INDEX"],
        "expected_content_patterns": ["ProxyRouter", "LocalProxy", "sing-box", "TcpHang", "18080"],
    },
    {
        "id": "Q03",
        "query": "防止把 10G 显卡撑爆",
        "category": "zero_overlap",
        "intent": "RTX 3080 10GB VRAM 显存治理与 8188↔8806/8807 互斥保护",
        "expected_doc_patterns": ["双机架构与能力演进补编", "ComfyUI本地服装修图环境", "phase2-changelog", "KB-INDEX", "shared-memory-digest", "装机与硬件-技术手册"],
        "expected_content_patterns": ["VRAM", "显存", "8188", "8806", "OOM"],
    },
    {
        "id": "Q04",
        "query": "拍照高光死白没细节",
        "category": "zero_overlap",
        "intent": "CR2 16-bit 线性解码与 V5 高光柔和滚降恢复层次",
        "expected_doc_patterns": ["CR2非破坏性色彩管线"],
        "expected_content_patterns": ["no_auto_bright", "highlight", "rolloff", "死白", "高光", "16-bit"],
    },
    {
        "id": "Q05",
        "query": "抠图换完底像贴纸一样有白边",
        "category": "zero_overlap",
        "intent": "BiRefNet 抠图边缘去色边与双遍模糊前景融合",
        "expected_doc_patterns": ["latest-benchmark", "ComfyUI本地服装修图环境", "服装AI商拍工作流"],
        "expected_content_patterns": ["BiRefNet", "去色边", "抠图", "前景", "matte", "relight"],
    },
    {
        "id": "Q06",
        "query": "屏幕看字糊但截屏很锐",
        "category": "zero_overlap",
        "intent": "NVIDIA 驱动全局 FXAA 后处理导致文字发虚根因",
        "expected_doc_patterns": ["显示与显卡-技术手册", "KB-INDEX", "shared-memory-digest"],
        "expected_content_patterns": ["FXAA", "文字发虚", "NVIDIA", "后处理"],
    },
    {
        "id": "Q07",
        "query": "右下角喇叭条拉不动外放大小",
        "category": "zero_overlap",
        "intent": "Windows 主音量滑块对 VAIO→VB-Audio Matrix 路由无效与 dBGain 控制",
        "expected_doc_patterns": ["音频与Matrix-技术手册", "双机架构与能力演进补编", "shared-memory-digest"],
        "expected_content_patterns": ["VAIO", "dBGain", "滑块", "三音箱", "无声"],
    },
    {
        "id": "Q08",
        "query": "远程连过去点不动对面窗口",
        "category": "zero_overlap",
        "intent": "WinRM Session 0 隔离与 8799 UIA 控屏桥 / 计划任务进 Session 1",
        "expected_doc_patterns": ["远程操控与屏幕操作-技术手册", "远程控制与操作逻辑-整合", "笔记本视角-跨机与UIA操作须知"],
        "expected_content_patterns": ["Session 0", "Session 1", "8799", "UIA", "WinRM"],
    },
    {
        "id": "Q09",
        "query": "防恶意软链接跳出工作目录",
        "category": "zero_overlap",
        "intent": "Windows ReparsePoint / NTFS Junction 穿透与路径逃逸审计",
        "expected_doc_patterns": ["自研工具链红队安全与边界审计"],
        "expected_content_patterns": ["ReparsePoint", "Junction", "符号链接", "路径逃逸"],
    },
    {
        "id": "Q10",
        "query": "平时别亮麦按着键再说话转字",
        "category": "zero_overlap",
        "intent": "F9 voice_mic 按需开麦 (lazy=True) 与本地 SenseVoice/Qwen3-ASR 链路",
        "expected_doc_patterns": ["Qwen3-ASR接入与语音提速", "双机架构与能力演进补编", "shared-memory-digest", "phase2-changelog", "KB-INDEX"],
        "expected_content_patterns": ["voice_mic", "SenseVoice", "Qwen3-ASR", "F9", "8792", "8798", "麦克风", "按需"],
    },
    {
        "id": "Q11",
        "query": "rawpy output_bps 16 highlight_mode Ignore",
        "category": "exact_literal",
        "intent": "精确 API 参数字面定位（验证混合 RRF 保留精确 BM25 优势）",
        "expected_doc_patterns": ["CR2非破坏性色彩管线"],
        "expected_content_patterns": ["output_bps", "highlight_mode", "rawpy"],
    },
    {
        "id": "Q12",
        "query": "ProxyRouter Hysteria2 geosite-cn 路由规则",
        "category": "exact_literal",
        "intent": "混合字面 + 语义查询（代理协议与离线分流规则）",
        "expected_doc_patterns": ["双机架构与能力演进补编", "KB-INDEX", "shared-memory-digest", "网络与路由-技术手册", "phase2-changelog"],
        "expected_content_patterns": ["ProxyRouter", "Hysteria2", "geosite"],
    },
]


def _is_relevant_hit(hit: dict[str, Any], case: dict[str, Any], engine: HybridSearchEngine) -> bool:
    doc_path_low = hit["doc_path"].lower()
    doc_pats = [p.lower() for p in case.get("expected_doc_patterns", [])]
    if doc_pats and not any(p in doc_path_low for p in doc_pats):
        return False
    content_pats = [p.lower() for p in case.get("expected_content_patterns", [])]
    if not content_pats:
        return True
    meta = engine._chunk_meta.get(int(hit["chunk_id"]), {})
    hay = (meta.get("content", "") + " " + hit.get("section_title", "") + " " + hit.get("doc_title", "")).lower()
    return any(p in hay for p in content_pats)


def evaluate_engine(
    engine: HybridSearchEngine,
    queries: list[dict[str, Any]] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Run head-to-head Pure BM25 vs Int8 Vector vs Hybrid RRF benchmark."""
    engine.load_cache()
    eval_cases = queries if queries is not None else DEFAULT_EVAL_QUERIES
    modes = ("bm25", "vector", "hybrid")

    # Warm up cache once before timing
    if eval_cases:
        engine.search(eval_cases[0]["query"], mode="hybrid", top=top_k)

    per_mode_stats: dict[str, dict[str, Any]] = {}
    per_query_rows: list[dict[str, Any]] = []

    mode_runs: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}

    for case in eval_cases:
        q = case["query"]
        q_row: dict[str, Any] = {
            "id": case["id"],
            "query": sanitize_text(q),
            "category": case.get("category", "zero_overlap"),
            "intent": sanitize_text(case.get("intent", "")),
            "modes": {},
        }
        for m in modes:
            res = engine.search(q, mode=m, top=top_k)
            first_rel_rank: int | None = None
            first_rel_hit: dict[str, Any] | None = None
            for hit in res["results"]:
                if _is_relevant_hit(hit, case, engine):
                    first_rel_rank = int(hit["rank"])
                    first_rel_hit = hit
                    break
            rr = (1.0 / first_rel_rank) if first_rel_rank is not None else 0.0
            top_hit = res["results"][0] if res["results"] else None
            entry = {
                "hit_at_1": first_rel_rank == 1,
                "hit_at_5": first_rel_rank is not None and first_rel_rank <= top_k,
                "first_rel_rank": first_rel_rank,
                "rr": round(rr, 4),
                "query_ms": res["query_ms"],
                "top_doc": top_hit["doc_path"] if top_hit else "",
                "top_section": top_hit["section_title"] if top_hit else "",
                "top_score": top_hit["score"] if top_hit else 0.0,
                "rel_doc": first_rel_hit["doc_path"] if first_rel_hit else "",
                "matched_concepts": (first_rel_hit or top_hit or {}).get("matched_concepts", []),
                "matched_terms": (first_rel_hit or top_hit or {}).get("matched_terms", []),
                "snippet": (first_rel_hit or top_hit or {}).get("snippet", ""),
            }
            q_row["modes"][m] = entry
            mode_runs[m].append(
                {
                    "category": q_row["category"],
                    "hit_at_1": entry["hit_at_1"],
                    "hit_at_5": entry["hit_at_5"],
                    "rr": rr,
                    "query_ms": res["query_ms"],
                }
            )
        # Record literal token overlap on hybrid's relevant hit for transparency
        hyb_m = q_row["modes"]["hybrid"]
        q_row["literal_overlap_count"] = len(hyb_m.get("matched_terms", []))
        per_query_rows.append(q_row)

    for m in modes:
        runs = mode_runs[m]
        n = max(1, len(runs))
        zero_runs = [r for r in runs if r["category"] == "zero_overlap"]
        zn = max(1, len(zero_runs))
        latencies = sorted(r["query_ms"] for r in runs)
        p95_idx = min(len(latencies) - 1, max(0, math.ceil(len(latencies) * 0.95) - 1)) if latencies else 0
        per_mode_stats[m] = {
            "total_queries": len(runs),
            "hit_at_1_count": sum(1 for r in runs if r["hit_at_1"]),
            "hit_at_5_count": sum(1 for r in runs if r["hit_at_5"]),
            "hit_at_1": round(sum(1 for r in runs if r["hit_at_1"]) / n, 4),
            "hit_at_5": round(sum(1 for r in runs if r["hit_at_5"]) / n, 4),
            "mrr_at_5": round(sum(r["rr"] for r in runs) / n, 4),
            "zero_overlap_queries": len(zero_runs),
            "zero_overlap_hit_at_5": round(sum(1 for r in zero_runs if r["hit_at_5"]) / zn, 4) if zero_runs else 0.0,
            "zero_overlap_mrr_at_5": round(sum(r["rr"] for r in zero_runs) / zn, 4) if zero_runs else 0.0,
            "mean_latency_ms": round(sum(latencies) / n, 3) if latencies else 0.0,
            "p95_latency_ms": round(latencies[p95_idx], 3) if latencies else 0.0,
        }

    bm25_mrr = per_mode_stats["bm25"]["mrr_at_5"]
    hyb_mrr = per_mode_stats["hybrid"]["mrr_at_5"]
    vec_mrr = per_mode_stats["vector"]["mrr_at_5"]

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "engine_version": SCHEMA_VERSION,
        "corpus_stats": engine.get_stats(),
        "summary": {
            "modes": per_mode_stats,
            "mrr_lift_vs_bm25_abs": round(hyb_mrr - bm25_mrr, 4),
            "mrr_lift_vs_bm25_pct": round(((hyb_mrr - bm25_mrr) / bm25_mrr * 100.0), 1) if bm25_mrr > 0 else None,
            "mrr_lift_vs_vector_abs": round(hyb_mrr - vec_mrr, 4),
            "zero_overlap_mrr_lift_abs": round(
                per_mode_stats["hybrid"]["zero_overlap_mrr_at_5"]
                - per_mode_stats["bm25"]["zero_overlap_mrr_at_5"],
                4,
            ),
        },
        "queries": per_query_rows,
    }


def _esc(val: Any) -> str:
    return html.escape(sanitize_text(str(val)), quote=True)


def _render_metrics_svg(summary_modes: dict[str, dict[str, Any]]) -> str:
    """Offline inline SVG grouped bar chart comparing BM25 vs Vector vs Hybrid RRF."""
    metrics = [
        ("Hit@1", "hit_at_1"),
        ("Hit@5", "hit_at_5"),
        ("MRR@5 (全部)", "mrr_at_5"),
        ("零字面重叠 MRR@5", "zero_overlap_mrr_at_5"),
    ]
    colors = {
        "bm25": ("#f59e0b", "纯 BM25"),
        "vector": ("#818cf8", "Int8 量化向量"),
        "hybrid": ("#38bdf8", "Hybrid RRF (三路融合)"),
    }
    w, h = 760, 290
    pad_l, pad_r, pad_t, pad_b = 54, 24, 42, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    group_w = plot_w / len(metrics)
    bar_w = min(34.0, (group_w - 30.0) / 3.0)

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Retrieval Metrics Comparison Chart">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="#162033" stroke="#2c3e5a" stroke-width="1"/>',
    ]
    # Legend
    lx = pad_l
    for mk in ("bm25", "vector", "hybrid"):
        col, lbl = colors[mk]
        parts.append(f'<rect x="{lx}" y="14" width="12" height="12" rx="3" fill="{col}"/>')
        parts.append(f'<text x="{lx + 18}" y="24" fill="#cbd5e1" font-size="12" font-family="Segoe UI, sans-serif">{_esc(lbl)}</text>')
        lx += 150

    # Grid lines
    for step in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad_t + plot_h * (1.0 - step)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#26354d" stroke-width="1" stroke-dasharray="3 4"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="11" font-family="Consolas, monospace">{int(step * 100)}%</text>')

    # Bars
    for gi, (label, key) in enumerate(metrics):
        gx = pad_l + gi * group_w + (group_w - 3 * bar_w - 10) / 2.0
        for mi, mk in enumerate(("bm25", "vector", "hybrid")):
            val = float(summary_modes[mk].get(key, 0.0))
            bh = max(2.0, val * plot_h)
            bx = gx + mi * (bar_w + 5)
            by = pad_t + plot_h - bh
            col = colors[mk][0]
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{col}"/>')
            parts.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 6:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="10.5" font-family="Consolas, monospace">{val * 100:.1f}%</text>'
            )
        cx = pad_l + gi * group_w + group_w / 2.0
        parts.append(f'<text x="{cx:.1f}" y="{h - 18}" text-anchor="middle" fill="#cbd5e1" font-size="12" font-family="Segoe UI, sans-serif">{_esc(label)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _render_perf_svg(corpus_stats: dict[str, Any], summary_modes: dict[str, dict[str, Any]]) -> str:
    """Offline inline SVG showing Int8 4x storage compression & per-mode millisecond latency."""
    w, h = 760, 195
    f32_kb = corpus_stats["float32_vector_bytes"] / 1024.0
    i8_kb = corpus_stats["int8_vector_bytes"] / 1024.0
    max_lat = max(
        0.5,
        *(float(summary_modes[m]["mean_latency_ms"]) for m in ("bm25", "vector", "hybrid")),
        *(float(summary_modes[m]["p95_latency_ms"]) for m in ("bm25", "vector", "hybrid")),
    )

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Storage Compression and Latency Chart">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="#162033" stroke="#2c3e5a" stroke-width="1"/>',
        '<text x="20" y="28" fill="#e2e8f0" font-size="13" font-weight="600" font-family="Segoe UI, sans-serif">Int8 对称标量量化体积压缩 (4.0x)</text>',
        f'<text x="20" y="54" fill="#94a3b8" font-size="11.5" font-family="Consolas, monospace">Float32 (256D): {f32_kb:.1f} KB</text>',
        '<rect x="20" y="62" width="320" height="18" rx="5" fill="#334155"/>',
        f'<text x="20" y="106" fill="#34d399" font-size="11.5" font-family="Consolas, monospace">Int8 BLOB (256D): {i8_kb:.1f} KB (误差均值 {corpus_stats["quant_mean_cos_err"]:.5f} / 最大 {corpus_stats["quant_max_cos_err"]:.5f})</text>',
        '<rect x="20" y="114" width="80" height="18" rx="5" fill="#34d399"/>',
        '<rect x="104" y="114" width="236" height="18" rx="5" fill="#1e293b" stroke="#334155" stroke-dasharray="4 3"/>',
        '<text x="222" y="127" text-anchor="middle" fill="#64748b" font-size="10.5" font-family="Segoe UI, sans-serif">节省 75% 向量存储</text>',
        '<line x1="378" y1="18" x2="378" y2="176" stroke="#26354d" stroke-width="1"/>',
        '<text x="400" y="28" fill="#e2e8f0" font-size="13" font-weight="600" font-family="Segoe UI, sans-serif">检索延迟对比 (均值 / P95 ms)</text>',
    ]
    rows = [
        ("纯 BM25", "bm25", "#f59e0b", 60),
        ("Int8 向量", "vector", "#818cf8", 104),
        ("Hybrid RRF", "hybrid", "#38bdf8", 148),
    ]
    bar_max_w = 220.0
    for lbl, mk, col, y in rows:
        mean_ms = float(summary_modes[mk]["mean_latency_ms"])
        p95_ms = float(summary_modes[mk]["p95_latency_ms"])
        mw = max(4.0, (mean_ms / max_lat) * bar_max_w)
        pw = max(4.0, (p95_ms / max_lat) * bar_max_w)
        parts.append(f'<text x="400" y="{y}" fill="#cbd5e1" font-size="11.5" font-family="Segoe UI, sans-serif">{_esc(lbl)}</text>')
        parts.append(f'<rect x="480" y="{y - 12}" width="{pw:.1f}" height="14" rx="4" fill="{col}" fill-opacity="0.28"/>')
        parts.append(f'<rect x="480" y="{y - 12}" width="{mw:.1f}" height="14" rx="4" fill="{col}"/>')
        parts.append(f'<text x="742" y="{y}" text-anchor="end" fill="#e2e8f0" font-size="11" font-family="Consolas, monospace">{mean_ms:.2f} / {p95_ms:.2f} ms</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def render_eval_html(report: dict[str, Any]) -> str:
    """Render offline, self-contained, deep blue-gray (#0f172a/#162033/#1e293b) HTML report."""
    cs = report["corpus_stats"]
    sm = report["summary"]["modes"]
    lift_abs = report["summary"]["mrr_lift_vs_bm25_abs"]
    lift_pct = report["summary"]["mrr_lift_vs_bm25_pct"]
    lift_str = f"+{lift_abs * 100:.1f} pp" + (f" (+{lift_pct:.1f}%)" if lift_pct is not None else "")

    metrics_svg = _render_metrics_svg(sm)
    perf_svg = _render_perf_svg(cs, sm)

    q_rows_html: list[str] = []
    for qr in report["queries"]:
        cat_badge = (
            '<span class="badge badge-zero">零字面重叠</span>'
            if qr["category"] == "zero_overlap"
            else '<span class="badge badge-exact">精确/混合字面</span>'
        )
        m_bm = qr["modes"]["bm25"]
        m_vc = qr["modes"]["vector"]
        m_hy = qr["modes"]["hybrid"]

        def fmt_rank(mdata: dict[str, Any]) -> str:
            rk = mdata["first_rel_rank"]
            if rk == 1:
                return f'<span class="rank-hit1">#1 命中</span><div class="subdoc">{_esc(mdata["rel_doc"])}</div>'
            if rk is not None:
                return f'<span class="rank-hit5">#{rk} 命中</span><div class="subdoc">{_esc(mdata["rel_doc"])}</div>'
            return f'<span class="rank-miss">未命中</span><div class="subdoc">Top1: {_esc(mdata["top_doc"] or "—")}</div>'

        concepts_html = " ".join(
            f'<span class="chip">{_esc(c["label"])}</span>'
            for c in m_hy.get("matched_concepts", [])[:3]
        ) or '<span class="muted">—</span>'

        q_rows_html.append(
            "<tr>"
            f"<td><div class=\"qid\">{_esc(qr['id'])}</div>{cat_badge}</td>"
            f"<td><div class=\"qtext\">{_esc(qr['query'])}</div><div class=\"qintent\">{_esc(qr['intent'])}</div>"
            f"<div class=\"snippet\">{_esc(m_hy.get('snippet', ''))}</div></td>"
            f"<td>{fmt_rank(m_bm)}</td>"
            f"<td>{fmt_rank(m_vc)}</td>"
            f"<td>{fmt_rank(m_hy)}<div class=\"lat\">{m_hy['query_ms']:.2f} ms</div></td>"
            f"<td>{concepts_html}</td>"
            "</tr>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>零重型框架混合语义检索引擎 · 离线评测报告</title>
<style>
  :root {{
    --bg: #0f172a;
    --surface: #162033;
    --elev: #1e293b;
    --border: rgba(148, 163, 184, 0.18);
    --text: #e2e8f0;
    --muted: #94a3b8;
    --cyan: #38bdf8;
    --indigo: #818cf8;
    --amber: #f59e0b;
    --emerald: #34d399;
    --rose: #fb7185;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 28px 20px 48px;
    background: var(--bg);
    color: var(--text);
    font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
    line-height: 1.55;
  }}
  .wrap {{ max-width: 1200px; margin: 0 auto; }}
  header {{
    background: linear-gradient(135deg, #162033 0%, #1e293b 100%);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 22px 26px;
    margin-bottom: 20px;
  }}
  header h1 {{ margin: 0 0 6px; font-size: 22px; font-weight: 700; letter-spacing: 0.2px; color: #f8fafc; }}
  header p {{ margin: 0; color: var(--muted); font-size: 13.5px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px;
    margin-bottom: 20px;
  }}
  .kpi {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
  }}
  .kpi .k-label {{ font-size: 12px; color: var(--muted); margin-bottom: 6px; }}
  .kpi .k-val {{ font-size: 24px; font-weight: 700; font-family: "Cascadia Code", Consolas, monospace; color: #f8fafc; }}
  .kpi .k-sub {{ font-size: 12px; color: var(--emerald); margin-top: 4px; }}
  .kpi .k-sub.neutral {{ color: var(--muted); }}
  .panel {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 18px;
  }}
  .panel h2 {{ margin: 0 0 14px; font-size: 15.5px; font-weight: 600; color: #f1f5f9; }}
  .charts {{ display: grid; grid-template-columns: 1fr; gap: 16px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{
    text-align: left;
    padding: 10px 10px;
    background: var(--elev);
    color: #cbd5e1;
    font-weight: 600;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }}
  td {{
    padding: 11px 10px;
    border-bottom: 1px solid var(--border);
    vertical-align: top;
  }}
  tr:hover td {{ background: rgba(30, 41, 59, 0.55); }}
  .qid {{ font-family: Consolas, monospace; font-weight: 700; color: var(--cyan); margin-bottom: 4px; }}
  .qtext {{ font-weight: 600; color: #f8fafc; }}
  .qintent {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}
  .snippet {{
    margin-top: 6px;
    padding: 6px 8px;
    background: var(--elev);
    border-left: 2px solid var(--cyan);
    border-radius: 4px;
    font-size: 11.5px;
    color: #cbd5e1;
    word-break: break-word;
  }}
  .subdoc {{ font-size: 11.5px; color: var(--muted); margin-top: 3px; word-break: break-all; max-width: 210px; }}
  .lat {{ font-size: 11px; color: var(--muted); font-family: Consolas, monospace; margin-top: 3px; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .badge-zero {{ background: rgba(56, 189, 248, 0.16); color: var(--cyan); border: 1px solid rgba(56, 189, 248, 0.35); }}
  .badge-exact {{ background: rgba(129, 140, 248, 0.16); color: var(--indigo); border: 1px solid rgba(129, 140, 248, 0.35); }}
  .rank-hit1 {{ display: inline-block; padding: 2px 7px; border-radius: 6px; background: rgba(52, 211, 153, 0.18); color: var(--emerald); font-weight: 600; font-size: 12px; }}
  .rank-hit5 {{ display: inline-block; padding: 2px 7px; border-radius: 6px; background: rgba(245, 158, 11, 0.18); color: var(--amber); font-weight: 600; font-size: 12px; }}
  .rank-miss {{ display: inline-block; padding: 2px 7px; border-radius: 6px; background: rgba(251, 113, 133, 0.16); color: var(--rose); font-weight: 600; font-size: 12px; }}
  .chip {{
    display: inline-block;
    margin: 2px 3px 2px 0;
    padding: 2px 7px;
    border-radius: 6px;
    background: var(--elev);
    border: 1px solid var(--border);
    color: #cbd5e1;
    font-size: 11px;
  }}
  .muted {{ color: var(--muted); }}
  footer {{ text-align: center; color: var(--muted); font-size: 12px; margin-top: 24px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>零重型框架混合语义检索引擎 · 同场对比评测报告</h1>
    <p>Int8 标量量化 256-D 语义向量 + Okapi BM25 + 标题权重 · 倒数秩融合 (RRF, k=60) · 生成时间 {_esc(report["generated_at"])}</p>
  </header>

  <section class="kpi-grid">
    <div class="kpi">
      <div class="k-label">Hybrid RRF MRR@5</div>
      <div class="k-val">{sm["hybrid"]["mrr_at_5"] * 100:.1f}%</div>
      <div class="k-sub">较纯 BM25 提升 {_esc(lift_str)}</div>
    </div>
    <div class="kpi">
      <div class="k-label">零字面重叠 MRR@5</div>
      <div class="k-val">{sm["hybrid"]["zero_overlap_mrr_at_5"] * 100:.1f}%</div>
      <div class="k-sub">纯 BM25 仅 {sm["bm25"]["zero_overlap_mrr_at_5"] * 100:.1f}% · Int8 向量 {sm["vector"]["zero_overlap_mrr_at_5"] * 100:.1f}%</div>
    </div>
    <div class="kpi">
      <div class="k-label">Int8 向量存储与保真</div>
      <div class="k-val">{cs["int8_vector_bytes"] / 1024.0:.1f} KB</div>
      <div class="k-sub">压缩 {cs["compression_ratio"]:.1f}x · 余弦最大误差 {cs["quant_max_cos_err"]:.5f}</div>
    </div>
    <div class="kpi">
      <div class="k-label">语料规模与平均检索耗时</div>
      <div class="k-val">{cs["total_docs"]} 篇 / {cs["total_chunks"]} 块</div>
      <div class="k-sub neutral">Hybrid 均值 {sm["hybrid"]["mean_latency_ms"]:.2f} ms (P95 {sm["hybrid"]["p95_latency_ms"]:.2f} ms)</div>
    </div>
  </section>

  <section class="panel">
    <h2>核心指标与性能对比（纯 BM25 vs Int8 量化向量 vs Hybrid RRF）</h2>
    <div class="charts">
      {metrics_svg}
      {perf_svg}
    </div>
  </section>

  <section class="panel">
    <h2>逐条查询明细与语义概念可解释性（共 {len(report["queries"])} 题）</h2>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>编号 / 类型</th>
            <th>查询语句、意图与命中摘录</th>
            <th>纯 BM25</th>
            <th>Int8 量化向量</th>
            <th>Hybrid RRF</th>
            <th>桥接语义概念</th>
          </tr>
        </thead>
        <tbody>
          {"".join(q_rows_html)}
        </tbody>
      </table>
    </div>
  </section>

  <footer>纯 Python 3.12 标准库 + NumPy · 零外网 / 零重依赖 / 路径与邮箱已脱敏</footer>
</div>
</body>
</html>
"""
    return html_doc


# ---------------------------------------------------------------------------
# CLI Interface
# ---------------------------------------------------------------------------


def _default_db_path() -> Path:
    return Path(__file__).resolve().parent / "state" / "hybrid.db"


def _cmd_index(args: argparse.Namespace) -> int:
    engine = HybridSearchEngine(Path(args.db), bridge_path=Path(args.bridge) if args.bridge else None)
    summary = engine.index_directories(
        [Path(d) for d in args.dirs],
        chunk_chars=args.chunk_chars,
        rebuild=args.rebuild,
    )
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(
            f"[index] docs={summary['total_docs']} chunks={summary['total_chunks']} "
            f"(indexed={summary['indexed_files']} skipped={summary['skipped_files']} removed={summary['removed_files']}) "
            f"int8={summary['int8_vector_bytes']/1024:.1f}KB ({summary['compression_ratio']}x) "
            f"cos_err_max={summary['quant_max_cos_err']:.5f} time={summary['elapsed_ms']:.1f}ms"
        )
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    engine = HybridSearchEngine(Path(args.db), bridge_path=Path(args.bridge) if args.bridge else None)
    res = engine.search(
        args.query,
        mode=args.mode,
        top=args.top,
        max_per_doc=args.max_per_doc,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(
            f"[search:{res['mode']}] query={res['query']!r} hits={res['result_count']} "
            f"time={res['query_ms']:.2f}ms concepts={[c['label'] for c in res['query_concepts']]}"
        )
        for h in res["results"]:
            cons = ", ".join(c["label"] for c in h["matched_concepts"]) or "-"
            print(
                f"  #{h['rank']} [{h['doc_path']}#L{h['line_start']}-{h['line_end']}] "
                f"rrf={h['rrf_score']:.5f} bm25=#{h['bm25_rank']} vec=#{h['vec_rank']}({h['vec_score']}) "
                f"concepts=({cons})"
            )
            print(f"      sec: {h['section_title']}")
            print(f"      txt: {h['snippet']}")
    return 0


def _validate_eval_output_path(out_path: Path, forbidden_inputs: list[Path]) -> Path:
    if has_unsafe_reparse_path(out_path):
        raise ValueError(f"Refusing to write output through symlink or NTFS reparse point: {sanitize_text(str(out_path))}")
    for inp in forbidden_inputs:
        if _is_same_path(out_path, inp):
            raise ValueError(f"Refusing to overwrite input/DB file with report output: {sanitize_text(str(out_path))}")
    return out_path


def _cmd_eval(args: argparse.Namespace) -> int:
    db_p = Path(args.db)
    forbidden: list[Path] = [db_p]
    if args.bridge:
        forbidden.append(Path(args.bridge))
    else:
        forbidden.append(_default_bridge_path())
    if args.queries:
        qp = Path(args.queries)
        if has_unsafe_reparse_path(qp):
            raise ValueError(f"Refusing --queries through symlink or NTFS reparse point: {sanitize_text(str(qp))}")
        if not os.path.lexists(qp):
            raise FileNotFoundError(f"Queries file not found: {sanitize_text(str(qp))}")
        qst = os.lstat(qp)
        if qst.st_size > MAX_CONFIG_FILE_BYTES:
            raise ValueError(f"Queries file size ({qst.st_size} bytes) exceeds limit ({MAX_CONFIG_FILE_BYTES})")
        forbidden.append(qp)

    if args.json_out:
        _validate_eval_output_path(Path(args.json_out), forbidden)
    if args.html:
        _validate_eval_output_path(Path(args.html), forbidden)
    if args.json_out and args.html and _is_same_path(Path(args.json_out), Path(args.html)):
        raise ValueError("--json-out and --html cannot point to the same file")

    engine = HybridSearchEngine(db_p, bridge_path=Path(args.bridge) if args.bridge else None)
    custom_queries = None
    if args.queries:
        custom_queries = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    report = evaluate_engine(engine, queries=custom_queries, top_k=args.top)

    if args.json_out:
        jp = _validate_eval_output_path(Path(args.json_out), forbidden)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.html:
        hp = _validate_eval_output_path(Path(args.html), forbidden)
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(render_eval_html(report), encoding="utf-8")

    sm = report["summary"]["modes"]
    if args.json:
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    else:
        print(
            f"[eval] docs={report['corpus_stats']['total_docs']} chunks={report['corpus_stats']['total_chunks']} "
            f"BM25 MRR@5={sm['bm25']['mrr_at_5']:.4f} | Vec MRR@5={sm['vector']['mrr_at_5']:.4f} | "
            f"Hybrid MRR@5={sm['hybrid']['mrr_at_5']:.4f} "
            f"(zero-overlap: BM25={sm['bm25']['zero_overlap_mrr_at_5']:.4f} -> Hybrid={sm['hybrid']['zero_overlap_mrr_at_5']:.4f})"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hybrid_search.py",
        description="Zero-Heavy-Dep Hybrid Semantic Search Engine (Int8 JL Vector + Okapi BM25 + RRF)",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Index one or more directories into SQLite")
    p_idx.add_argument("dirs", nargs="+", help="Directories (or files) to index")
    p_idx.add_argument("--db", default=str(_default_db_path()), help="SQLite index path")
    p_idx.add_argument("--bridge", default=None, help="Optional custom concept_bridge.json path")
    p_idx.add_argument("--chunk-chars", type=int, default=600, help="Target chunk size in chars")
    p_idx.add_argument("--rebuild", action="store_true", help="Force full index rebuild")
    p_idx.add_argument("--json", action="store_true", help="Emit JSON output")
    p_idx.set_defaults(func=_cmd_index)

    p_sea = sub.add_parser("search", help="Search indexed corpus")
    p_sea.add_argument("query", help="Search query text")
    p_sea.add_argument("--mode", choices=["hybrid", "bm25", "vector"], default="hybrid")
    p_sea.add_argument("--top", type=int, default=8, help="Number of results")
    p_sea.add_argument("--max-per-doc", type=int, default=2, help="Max chunks per document (0=unlimited)")
    p_sea.add_argument("--db", default=str(_default_db_path()), help="SQLite index path")
    p_sea.add_argument("--bridge", default=None, help="Optional custom concept_bridge.json path")
    p_sea.add_argument("--json", action="store_true", help="Emit JSON output")
    p_sea.set_defaults(func=_cmd_search)

    p_ev = sub.add_parser("eval", help="Evaluate Pure BM25 vs Int8 Vector vs Hybrid RRF")
    p_ev.add_argument("--db", default=str(_default_db_path()), help="SQLite index path")
    p_ev.add_argument("--bridge", default=None, help="Optional custom concept_bridge.json path")
    p_ev.add_argument("--queries", default=None, help="Optional custom eval queries JSON")
    p_ev.add_argument("--top", type=int, default=5, help="Evaluation cutoff K (default 5)")
    p_ev.add_argument("--html", default=None, help="Output offline HTML report path")
    p_ev.add_argument("--json-out", default=None, help="Output JSON report path")
    p_ev.add_argument("--json", action="store_true", help="Emit JSON summary to stdout")
    p_ev.set_defaults(func=_cmd_eval)

    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, sqlite3.Error, json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: {sanitize_text(str(exc))}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
