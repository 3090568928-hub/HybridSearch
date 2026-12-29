# 离线中英混合语义检索引擎（HybridSearch）

> 纯 NumPy 256 维 Int8 量化向量、Okapi BM25 与 RRF 融合的本地检索引擎。

[![CI](https://github.com/3090568928-hub/HybridSearch/actions/workflows/ci.yml/badge.svg)](https://github.com/3090568928-hub/HybridSearch/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-475569)](LICENSE)

## 核心能力

- **零重型模型依赖**：无需 PyTorch、Sentence-Transformers 或 FAISS，仅依赖 `numpy>=1.26` 与 Python 3.12+ 标准库即可离线建库检索。
- **256 维 Int8 对称量化（4× 压缩）**：结合正交概念子空间与稀疏高斯 Johnson-Lindenstrauss 词法投影，单块向量仅 `256` 字节（对比 Float32 `1024` 字节），余弦误差 `<0.01`。
- **三路召回与 RRF 融合**：同时融合 Okapi BM25 精确词法、Int8 稠密向量余弦及标题/小节权重，兼顾语义近义匹配与精确标识符查找。
- **通用双语概念桥（`concept_bridge.json`）**：内置 43 个通用技术/图像/音频/网络/存储/安全概念簇，支持 `--bridge` 自定义扩展。

## 快速开始

```bash
pip install -r requirements.txt

# 1. 增量索引本地文档目录（SQLite WAL + mtime_ns/size）
python -B hybrid_search.py index ./docs --db ./state/index.db --json

# 2. 中英混合检索（支持 hybrid / bm25 / vector 三种模式）
python -B hybrid_search.py search "防止显卡爆显存" --mode hybrid --top 5 --db ./state/index.db --json

# 3. 对比评测纯 BM25、Int8 向量与 Hybrid RRF 并导出离线 HTML
python -B hybrid_search.py eval --db ./state/index.db --html ./state/eval.html --json
```

## 设计原则与安全边界

- **恶意文件与凭证过滤**：内置 `10 MiB` 二进制炸弹上限、驼峰凭证文件名排除与符号链接/NTFS 重解析点阻断。
- **只读查询与隐私脱敏**：支持只读 SQLite 安全访问；HTML 与 JSON 输出自动脱敏路径、邮箱与令牌并转义 XSS。
- **离线验证**：运行 `python -B -m unittest discover -s tests -v` 执行全离线测试。

---

<details>
<summary>English Documentation</summary>

# HybridSearch

**Pure NumPy Bilingual Offline Hybrid Semantic Search Engine**

Repository: <https://github.com/3090568928-hub/HybridSearch>

## Architecture

```mermaid
flowchart LR
    A["Local Markdown / TXT / Code"] --> B["Heading-Aware Chunking\nSecurity & Secret Filter"]
    B --> C["SQLite WAL Incremental Index\n(mtime_ns + size)"]
    C --> D["Okapi BM25 Recall"]
    C --> E["256-D Int8 Vector Recall\n(Concept Bridge + JL Projection)"]
    C --> F["Title & Section Boost"]
    D --> G["RRF Rank Fusion"]
    E --> G
    F --> G
    G --> H["Sub-10ms Results / Offline HTML Eval"]
```

## Key Features

- **Dependencies**: Python 3.12+ and `numpy>=1.26` only. Zero PyTorch/FAISS/network calls, `sys.dont_write_bytecode = True`.
- **Architecture**: Orthogonal concept subspace + sparse-Gaussian Johnson-Lindenstrauss lexical projection (256-D unit vector), Int8 symmetric scalar quantization (4.0× compression), and 3-path recall (Okapi BM25 + Int8 vector cosine + title/section match) fused via Reciprocal Rank Fusion (RRF).
- **Hardening**: 10 MiB binary-bomb limits, credential filename exclusion, symlink/NTFS reparse-point defenses, read-only SQLite safety, path/email/secret redaction, and deep blue-gray XSS-safe inline SVG HTML evaluation reports.
- **Generic concept bridge**: Ships with 43 clean, generic bilingual technical/imaging/audio/infra clusters in `concept_bridge.json` (customizable via `--bridge`).

## Quick Start

```bash
pip install -r requirements.txt
python -B hybrid_search.py --version
python -B hybrid_search.py index ./docs --db ./state/index.db --json
python -B hybrid_search.py search "prevent gpu oom" --mode hybrid --top 5 --db ./state/index.db --json
python -B hybrid_search.py eval --db ./state/index.db --html ./state/eval.html --json
```

## Testing

```bash
python -B -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)

</details>
