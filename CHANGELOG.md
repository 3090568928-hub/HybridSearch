# Changelog

All notable changes to **HybridSearch** are documented in this file.

## [1.0.0] - 2026-12-29

### Added
- Zero-heavy-dependency bilingual hybrid semantic search engine (`hybrid_search.py`, Python 3.12 stdlib + `numpy>=1.26`).
- 256-D dense unit vectors combining orthogonal concept subspace + Johnson-Lindenstrauss sparse-Gaussian lexical projection, compressed with Int8 symmetric scalar quantization (4.0× smaller payload, `<0.01` cosine error).
- Three-path recall (Okapi BM25 + Int8 vector cosine + title/section match) fused via Reciprocal Rank Fusion (RRF) with explainability.
- Generic bilingual `concept_bridge.json` (43 domain clusters across imaging, network, systems, audio, storage, AI, devops, and security).
- Hardened SQLite WAL incremental indexer with 10 MiB binary-bomb limits, camelCase credential exclusions, symlink/NTFS reparse-point defenses, and path/email/token redaction.
- Self-contained deep blue-gray inline SVG HTML evaluation report (`eval --html`).
- `__version__ = "1.0.0"`, `--version`, UTF-8 stdout/stderr reconfiguration, and `os.path.realpath` short-path compatibility.
- Cross-platform GitHub Actions CI (`ubuntu-latest` + `windows-latest`).
