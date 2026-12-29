# 离线中英混合语义检索与 Int8 量化引擎（HybridSearch）

**纯 Python 3.12 标准库 + NumPy · 256 维 Int8 量化 4× 压缩 · BM25 + RRF 融合 · 毫秒级离线秒搜**

[![CI](https://github.com/3090568928-hub/HybridSearch/actions/workflows/ci.yml/badge.svg)](https://github.com/3090568928-hub/HybridSearch/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB.svg)](https://www.python.org/)

仓库地址：<https://github.com/3090568928-hub/HybridSearch>

---

## 核心特性

- **零重型模型依赖**：无需 PyTorch / Sentence-Transformers / FAISS，仅需 `numpy>=1.26`，本地几秒即可建库秒搜。
- **256 维 Int8 对称量化（4× 压缩）**：正交概念子空间 + Johnson-Lindenstrauss 稀疏高斯词法投影，单块向量仅 `256` 字节（对比 Float32 `1024` 字节），余弦误差 `<0.01`。
- **三路召回 + RRF 融合**：同时融合 Okapi BM25 精确词法、Int8 稠密向量语义余弦、标题/小节权重，兼顾「口语零重合提问」与「精确 API 参数字面查找」。
- **内置通用双语概念桥 (`concept_bridge.json`)**：覆盖 43 个通用技术/图像/音频/网络/存储/安全概念簇，支持 `--bridge` 自定义扩展。
- **红队安全加固**：10 MiB 二进制炸弹拦截、驼峰凭证文件排除、软链接/NTFS 重解析点阻断、只读 SQLite 查询、报告路径/邮箱/令牌全脱敏与 XSS 转义。

## 混合检索架构图

```mermaid
flowchart LR
    A["本地 Markdown / TXT / 代码"] --> B["标题感知切块<br/>安全与密钥过滤"]
    B --> C["SQLite WAL 增量索引<br/>(mtime_ns + size)"]
    C --> D["Okapi BM25 词法召回"]
    C --> E["256D Int8 量化向量召回<br/>(概念桥 + JL 投影)"]
    C --> F["标题与小节加权召回"]
    D --> G["RRF 倒数排名融合<br/>可解释相关性打分"]
    E --> G
    F --> G
    G --> H["毫秒级检索结果 / 离线 HTML 评测"]
```

## 快速上手

```bash
pip install -r requirements.txt

# 查看版本
python -B hybrid_search.py --version

# 1. 增量索引本地文档目录
python -B hybrid_search.py index ./docs --db ./state/index.db --json

# 2. 中英混合语义秒搜（支持 hybrid / bm25 / vector）
python -B hybrid_search.py search "防止显卡爆显存" --mode hybrid --top 5 --db ./state/index.db --json

# 3. 评测纯 BM25 vs Int8 向量 vs Hybrid RRF 并导出离线 HTML
python -B hybrid_search.py eval --db ./state/index.db --html ./state/eval.html --json
```

## 离线测试

```bash
python -B -m unittest discover -s tests -v
```

<details>
<summary>English Documentation</summary>

### HybridSearch — Pure NumPy Bilingual Offline Hybrid Semantic Search Engine

- **Dependencies**: Python 3.12+ and `numpy>=1.26` only. Zero PyTorch/FAISS/network calls, `sys.dont_write_bytecode = True`.
- **Architecture**: Orthogonal concept subspace + sparse-Gaussian Johnson-Lindenstrauss lexical projection (256-D unit vector), Int8 symmetric scalar quantization (4.0× compression), and 3-path recall (Okapi BM25 + Int8 vector cosine + title/section match) fused via Reciprocal Rank Fusion (RRF).
- **Hardening**: 10 MiB binary-bomb limits, credential filename exclusion, symlink/NTFS reparse-point defenses, read-only SQLite safety, path/email/secret redaction, and deep blue-gray XSS-safe inline SVG HTML evaluation reports.
- **Generic concept bridge**: Ships with 43 clean, generic bilingual technical/imaging/audio/infra clusters in `concept_bridge.json` (customizable via `--bridge`).
- **License**: MIT.

</details>

## License

[MIT](LICENSE)
