# 离线中英混合语义检索引擎（HybridSearch）

> 纯 NumPy 256 维 Int8 对称量化向量、Okapi BM25 与 RRF 倒数排名融合的本地混合检索引擎。

[![CI](https://github.com/3090568928-hub/HybridSearch/actions/workflows/ci.yml/badge.svg)](https://github.com/3090568928-hub/HybridSearch/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v1.0.0-38bdf8)](CHANGELOG.md)
[![Deps](https://img.shields.io/badge/deps-NumPy%20%3E%3D1.26-475569)](#安装与依赖)
[![License: MIT](https://img.shields.io/badge/license-MIT-475569)](LICENSE)

## 项目定位与核心价值

本地知识库与代码文档检索通常面临两难：纯关键词（BM25）无法匹配跨语言或口语化同义提问（如搜「防止显卡爆显存」找不到写着 `GPU OOM guard` 的文档）；而引入 PyTorch、Sentence-Transformers 与 FAISS 又会带来数 GB 的权重下载、显存占用和环境依赖。

`HybridSearch` 仅依赖轻量的 `numpy>=1.26` 与 Python 3.12+ 标准库，在完全离线、零 GPU 的前提下构建 **4× 压缩的 256 维 Int8 量化向量**，将精确词法与概念语义召回经 RRF 融合，兼顾零重合跨语言查询与精确标识符查找。

## 目录导航

- [混合检索架构图](#混合检索架构图)
- [核心功能与量化算法](#核心功能与量化算法)
- [安装与依赖](#安装与依赖)
- [完整 CLI 参考与实战示例](#完整-cli-参考与实战示例)
- [内置概念桥与自定义扩展](#内置概念桥与自定义扩展)
- [设计原则与安全边界](#设计原则与安全边界)
- [目录结构与离线单测](#目录结构与离线单测)
- [常见问题排障](#常见问题排障)
- [English Documentation](#english-documentation)

## 混合检索架构图

```mermaid
flowchart LR
    DOC["本地文档与代码 (Markdown / TXT / Code)"] --> CHK["chunk_markdown (标题感知切块)"]
    DOC --> SEC["safe_discover_files (敏感文件与重解析点过滤)"]
    SEC --> CHK
    CHK --> DB["SQLite WAL 增量索引 (mtime_ns + size)"]
    DB --> P1["Okapi BM25 词法召回 (K1=1.5, B=0.75)"]
    DB --> P2["256D Int8 向量余弦召回 (概念桥 + JL 投影)"]
    DB --> P3["标题与小节加权召回"]
    P1 --> RRF["RRF 倒数排名融合 (RRF_K=60)"]
    P2 --> RRF
    P3 --> RRF
    RRF --> OUT["Top-K 可解释排序结果 / 离线 HTML 评测"]
```

## 核心功能与量化算法

### 三种检索模式对比

| 模式（`--mode`） | 召回路径 | 优势场景 | 典型局限 |
| :--- | :--- | :--- | :--- |
| **`bm25`** | Okapi BM25 词法匹配（`K1=1.5`、`B=0.75`） | 精确函数名、参数名、报错码、专有标识符 | 难以命中中英跨语或同义改写提问 |
| **`vector`** | 256 维 Int8 量化余弦相似度（`CONCEPT_DIM=64` + JL 稀疏投影） | 语义概念、跨语言近义表达 | 对极短罕见标识符精确度低于 BM25 |
| **`hybrid`（默认）** | 三路召回 + RRF 倒数排名融合（`RRF_K=60`） | 兼顾零重合跨语言语义与精确 API 查找 | — |

### 核心向量与量化参数（源码常量）

| 常量 | 数值 | 工程作用 |
| :--- | :---: | :--- |
| `VECTOR_DIM` | `256` | 单位向量总维度 |
| `CONCEPT_DIM` | `64` | 正交概念子空间维度（配合 `CONCEPT_SAT_ALPHA=2.8`、`CONCEPT_SAT_K=4.5` 饱和抑制） |
| `JL_SPARSITY` | `12` | Johnson-Lindenstrauss 稀疏高斯词法投影非零数 |
| `ROTATION_SEED` | `20261229` | 确定性正交旋转种子，确保索引跨进程可复现 |
| `QUERY_CONCEPT_MIX` | `0.8` | 查询侧概念向量混合权重 |
| `BM25_K1` / `BM25_B` | `1.5` / `0.75` | 标准 Okapi BM25 词频饱和与长度归一化参数 |
| `RRF_K` | `60` | 倒数排名融合平滑常数 |
| `MAX_JL_CACHE_SIZE` | `65,536` | 有界 JL Token 投影缓存，防止内存无限增长 |

**Int8 对称量化（4.0× 压缩）**：每个 `256` 维 Float32 向量（`1,024` 字节）通过 `quantize_int8()` 对称量化为 `256` 字节 Int8 数组及缩放因子，内置 `measure_quantization_error()` 可量化余弦误差（基准 `< 0.01`）。

## 安装与依赖

仅依赖 `numpy>=1.26` 与 Python 3.12+ 标准库（无需 PyTorch / FAISS）：

```bash
git clone https://github.com/3090568928-hub/HybridSearch.git
cd HybridSearch
pip install -r requirements.txt
python -B hybrid_search.py --version
```

## 完整 CLI 参考与实战示例

### 子命令与参数速查表

| 子命令 | 必填参数 | 可选参数与默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| 全局 | — | `--version`、`-h/--help` | 查看版本与帮助 |
| **`index`** | `dirs [dirs ...]` | `--db <path>`（默认库路径）、`--bridge <json>`、`--chunk-chars`（默认 `600`）、`--rebuild`、`--json` | 增量索引目录或文件至 SQLite |
| **`search`** | `query` | `--mode {hybrid,bm25,vector}`（默认 `hybrid`）、`--top`（默认 `8`）、`--max-per-doc`（默认 `2`，`0` 不限）、`--db`、`--bridge`、`--json` | 检索已建索引语料 |
| **`eval`** | 无 | `--db`、`--bridge`、`--queries <json>`、`--top`（默认 `5`）、`--html <path>`、`--json-out <path>`、`--json` | 对比评测 `bm25` / `vector` / `hybrid` 并输出报告 |

### 实战命令示例

```bash
# 1. 增量索引本地文档目录（按 mtime_ns + size 跳过未修改文件）
python -B hybrid_search.py index ./docs --db ./state/index.db --chunk-chars 600 --json

# 2. 切换概念桥或强制全量重建索引
python -B hybrid_search.py index ./docs --db ./state/index.db \
  --bridge ./concept_bridge.json --rebuild --json

# 3. 执行中英混合检索并限制每篇文档最多返回 2 个片段
python -B hybrid_search.py search "防止显卡爆显存" --mode hybrid \
  --top 5 --max-per-doc 2 --db ./state/index.db --json

# 4. 运行纯 BM25 vs Int8 向量 vs Hybrid RRF 对标评测并导出离线 HTML
python -B hybrid_search.py eval --db ./state/index.db --top 5 \
  --html ./state/eval.html --json-out ./state/eval.json --json
```

典型 `search` 概念：每条 `SearchHit` 均携带综合得分及路径/小节定位信息，便于核查命中来源与调整 `--max-per-doc` 或 `--mode`。

## 内置概念桥与自定义扩展

仓库默认附带 **`concept_bridge.json`**，内置 **44 个**通用中英双语技术概念簇（覆盖计算机图形、图像处理、音频信号、网络代理、存储数据库、容器运维与安全工程等常见领域），零私有业务词或本机路径。

如需适配特定业务域，可复制 `concept_bridge.json` 并通过 `--bridge <自定义路径>` 加载（文件上限 `16 MiB`），无需修改任何源码。

## 设计原则与安全边界

- **文件大小与内存上限**：`MAX_INDEX_FILE_BYTES = 10 MiB`（拦截超大二进制/文本炸弹）、`MAX_CONFIG_FILE_BYTES = 16 MiB`（限制概念桥与评测查询 JSON）、`MAX_QUERY_CHARS = 262,144`、`MAX_QUERY_UNIQUE_TERMS = 2,048`、`SQLITE_IN_BATCH_SIZE = 450`。
- **凭证与重解析点防御**：`is_sensitive_file()` 自动排除敏感与驼峰凭证文件名；`is_reparse_or_symlink()` / `has_unsafe_reparse_path()` 阻断符号链接与 NTFS 重解析点（`FILE_ATTRIBUTE_REPARSE_POINT`）。
- **只读与脱敏输出**：`eval` 与 `search` 安全读取 SQLite；离线 HTML 报告采用深蓝灰配色，对路径、邮箱与密钥执行脱敏并完整转义 XSS，零外网 CDN。
- **已知限制**：概念语义泛化能力取决于 `concept_bridge.json` 覆盖面，不等价于大参数神经嵌入模型；面向极长专有术语领域建议扩充概念簇。

## 目录结构与离线单测

```text
HybridSearch/
├── .github/workflows/ci.yml   # Windows + Linux Python 3.12 离线 CI
├── tests/
│   └── test_hybrid_search.py  # 量化误差、BM25/RRF、安全边界与 CLI 单测
├── CHANGELOG.md
├── concept_bridge.json        # 44 簇通用中英双语技术概念桥
├── hybrid_search.py           # 单文件引擎与 CLI（2,698 行）
├── LICENSE                    # MIT
├── pyproject.toml
├── README.md
└── requirements.txt           # numpy>=1.26
```

运行字节编译与全量离线测试：

```bash
python -B -m compileall -q hybrid_search.py tests
python -B -m unittest discover -s tests -v
```

## 常见问题排障

| 现象 | 常见原因 | 处理方式 |
| :--- | :--- | :--- |
| 报错 `No module named 'numpy'` | 未安装唯一依赖 `numpy` | 执行 `pip install -r requirements.txt` |
| 某大文件未被索引 | 体积超过 `10 MiB` 安全上限或命中敏感文件名规则 | 拆分超大文档或核对文件名是否含凭证特征 |
| 中英文近义词未召回 | 领域新词尚未收录在 `concept_bridge.json` | 复制概念桥文件增加对应中英同义簇后通过 `--bridge` 传入 |
| 更新文档后结果仍是旧片段 | 索引未重新执行增量扫描 | 再次执行 `index`（必要时附加 `--rebuild`） |
| 评测报告中某文档占满前列 | `--max-per-doc` 设得过大或设为 `0` | 将 `--max-per-doc` 设为 `1` 或 `2` 提升文档多样性 |

## 开源协议

基于 [MIT License](LICENSE) 开源。

---

<details>
<summary>English Documentation</summary>

# HybridSearch (v1.0.0)

**Repository:** <https://github.com/3090568928-hub/HybridSearch>

Zero-heavy-dependency bilingual offline hybrid semantic search engine built solely on Python 3.12+ stdlib and `numpy>=1.26`.

## Architecture & Highlights

- **Compact 256-D Int8 Quantized Vectors (4× compression)**: Orthogonal concept subspace (`CONCEPT_DIM=64`) + sparse-Gaussian Johnson-Lindenstrauss lexical projection (`JL_SPARSITY=12`, `ROTATION_SEED=20261229`) symmetrically quantized to Int8 (`256 B` vs `1,024 B` Float32).
- **3-Path Recall + RRF Fusion**: Combines Okapi BM25 (`K1=1.5`, `B=0.75`), Int8 cosine similarity, and title/section weights via Reciprocal Rank Fusion (`RRF_K=60`).
- **Generic Bilingual Concept Bridge (`concept_bridge.json`)**: Ships with 44 clean technical clusters covering imaging, audio, networking, storage, containers, and security (customizable via `--bridge`).
- **Hardened Discovery**: 10 MiB corpus file cap, 16 MiB config cap, bounded JL cache (`65,536`), credential filename exclusion, symlink/NTFS reparse-point defenses, and redacted XSS-safe offline HTML evaluation reports.

## Quick Start & Tests

```bash
pip install -r requirements.txt
python -B hybrid_search.py index ./docs --db ./state/index.db --json
python -B hybrid_search.py search "prevent gpu oom" --mode hybrid --top 5 --db ./state/index.db --json
python -B hybrid_search.py eval --db ./state/index.db --html ./state/eval.html --json

python -B -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)

</details>
