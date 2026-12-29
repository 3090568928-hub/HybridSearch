#!/usr/bin/env python3
"""Comprehensive offline unit tests for hybrid_search.py (20 tests, zero external deps)."""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_DIR = Path(os.path.realpath(__file__)).parent.parent
TOOL_DIR = REPO_DIR
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import hybrid_search as hs


def _fake_win_path(user: str, *parts: str) -> str:
    return "\\".join(("C:", "Users", user, *parts))


class HybridSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="hs_test_"))

    def tearDown(self) -> None:
        # Clean up any NTFS junctions safely before removing temp dir
        for root, dirs, _ in os.walk(self.tmp, topdown=True):
            for d in list(dirs):
                dp = Path(root) / d
                if hs.is_reparse_or_symlink(dp):
                    try:
                        os.rmdir(dp)
                    except OSError:
                        pass
                    dirs.remove(d)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write(self, rel: str, content: str) -> Path:
        p = self.tmp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return p

    # 1. Int8 symmetric scalar quantization cosine error < 0.01 (and strictly < 0.015)
    def test_01_int8_quantization_cosine_error_under_threshold(self) -> None:
        rng = np.random.default_rng(42)
        vk = hs.VectorKernel(num_concepts=48)
        # Mix sparse 1-hot concept vectors + dense random vectors, then rotate like production
        z = rng.standard_normal((160, hs.VECTOR_DIM)).astype(np.float32)
        z[:30] = 0.0
        for i in range(30):
            z[i, i % hs.CONCEPT_DIM] = 1.0
        v_f32 = vk.rotate_and_normalize_batch(z)
        q_mat, scales, _ = hs.quantize_batch_int8(v_f32)
        stats = hs.measure_quantization_error(v_f32, q_mat, scales, sample_pairs=600)

        self.assertLess(stats["max_cos_err"], 0.010, f"Max cosine error too high: {stats}")
        self.assertLess(stats["mean_cos_err"], 0.003, f"Mean cosine error too high: {stats}")

        # Single-vector round-trip check
        q0, s0 = hs.quantize_int8(v_f32[0])
        v0_hat = hs.dequantize_int8(q0, s0)
        cos_self = float(np.dot(v_f32[0], v0_hat) / (np.linalg.norm(v_f32[0]) * np.linalg.norm(v0_hat)))
        self.assertGreater(cos_self, 0.999)

    # 2. Exact 4x storage compression verified both in memory and in SQLite BLOB
    def test_02_int8_storage_compression_4x(self) -> None:
        corpus = self.tmp / "corpus"
        self._write("corpus/a.md", "# Title A\n\nProxyRouter sing-box 18080 routing config.\n")
        self._write("corpus/b.md", "# Title B\n\nCR2 16-bit linear decode highlight_rolloff.\n")
        db = self.tmp / "state" / "idx.db"
        eng = hs.HybridSearchEngine(db)
        summary = eng.index_directories([corpus])

        self.assertEqual(summary["vector_dim"], 256)
        self.assertEqual(summary["compression_ratio"], 4.0)
        self.assertEqual(summary["float32_vector_bytes"], summary["int8_vector_bytes"] * 4)

        conn = sqlite3.connect(str(db))
        try:
            blobs = [r[0] for r in conn.execute("SELECT vec_q FROM chunks").fetchall()]
        finally:
            conn.close()
        self.assertGreaterEqual(len(blobs), 2)
        for b in blobs:
            self.assertEqual(len(b), 256)  # 256 int8 bytes vs 1024 float32 bytes

    # 3. Concept bridge has >= 40 clusters and guards short ASCII word boundaries
    def test_03_concept_bridge_loaded_40_plus_clusters(self) -> None:
        bridge = hs.ConceptBridge.from_json(TOOL_DIR / "concept_bridge.json")
        self.assertGreaterEqual(len(bridge.clusters), 40)

        pairs = [
            ("衣服发黄偏暖", "white_balance color_match ciede2000", "c_wb_color_cast"),
            ("反重力突然连不上网", "LocalProxy TcpHang sing-box ProxyRouter", "c_proxy_disconnect"),
            ("防止把 10G 显卡撑爆", "VRAM nvidia-smi 8188 8806", "c_vram_oom_guard"),
            ("拍照高光死白没细节", "linear_16bit highlight_rolloff CR2", "c_highlight_clip_hdr"),
            ("去黑边消贴纸感", "relight ambient_blend contact_boost BiRefNet", "c_edge_halo_relight"),
            ("以图搜图找同款", "dHash HSV local-finder", "c_image_search_dedup"),
        ]
        for q_text, d_text, expected_cid in pairs:
            qc = bridge.extract(q_text)
            dc = bridge.extract(d_text)
            self.assertIn(expected_cid, qc, f"Query missing concept {expected_cid}: {q_text}")
            self.assertIn(expected_cid, dc, f"Doc missing concept {expected_cid}: {d_text}")

        # Word-boundary guard: short ASCII terms like 'cr2', 'tun', 'ci', 'pe', 'adb' must NOT false-fire inside words
        noisy = bridge.extract("request opportunity recipe special science tuning")
        self.assertNotIn("c_proxy_split_tunnel", noisy)
        self.assertNotIn("c_git_github_ci", noisy)
        self.assertNotIn("c_reverse_engineering", noisy)

    # 4. Bilingual tokenizer handles CJK bigrams, lexicon, camelCase/snake_case, ΔE, stemming
    def test_04_bilingual_tokenizer_cjk_and_ascii_stemming(self) -> None:
        bridge = hs.ConceptBridge.from_json(TOOL_DIR / "concept_bridge.json")
        tok = hs.Tokenizer(bridge.zh_lexicon)
        toks = tok.tokenize("ProxyRouter running highlight_rolloff ΔE00 衣服发黄怎么拉齐")
        self.assertIn("proxyrouter", toks)
        self.assertIn("proxy", toks)
        self.assertIn("router", toks)
        self.assertIn("run", toks)
        self.assertIn("highlight_rolloff", toks)
        self.assertIn("highlight", toks)
        self.assertIn("rolloff", toks)
        self.assertIn("deltae", toks)
        self.assertIn("衣服发黄", toks)
        self.assertNotIn("怎么", toks)  # stopword filtered

    # 5. Markdown heading-aware chunker tracks hierarchy and ignores # inside fenced code
    def test_05_markdown_heading_chunking_and_fenced_code_safety(self) -> None:
        md = (
            "# Master Guide\n\nIntro paragraph.\n\n"
            "## Color Pipeline\n\n"
            "```python\n"
            "# Not a Markdown heading!\n"
            "x = 1\n"
            "```\n\n"
            "### Highlight Recovery\n\n"
            + ("Long technical detail about 16-bit linear tone mapping. " * 25)
            + "\n"
        )
        title, chunks = hs.chunk_markdown(md, fallback_title="fallback", chunk_chars=300, overlap_chars=40)
        self.assertEqual(title, "Master Guide")
        self.assertGreaterEqual(len(chunks), 4)
        # Ensure '# Not a Markdown heading!' never became a section_title
        for ch in chunks:
            self.assertNotIn("Not a Markdown heading", ch.section_title)
            self.assertGreaterEqual(ch.line_end, ch.line_start)
        hi_sections = [c.section_title for c in chunks if "Highlight Recovery" in c.section_title]
        self.assertTrue(hi_sections)
        self.assertEqual(hi_sections[0], "Master Guide > Color Pipeline > Highlight Recovery")

    # 6. BM25 exact literal recall ranks exact technical identifier #1
    def test_06_bm25_exact_literal_recall(self) -> None:
        corpus = self.tmp / "corpus"
        self._write("corpus/d1.md", "# Audio\n\nVB-Audio Matrix routing configuration.\n")
        self._write("corpus/d2.md", "# Decode\n\nUse rawpy output_bps=16 and HighlightMode.Ignore for CR2.\n")
        self._write("corpus/d3.md", "# Proxy\n\nProxyRouter sing-box 18080.\n")
        eng = hs.HybridSearchEngine(self.tmp / "idx.db")
        eng.index_directories([corpus])

        res = eng.search("rawpy output_bps HighlightMode.Ignore", mode="bm25", top=3)
        self.assertGreaterEqual(res["result_count"], 1)
        self.assertEqual(res["results"][0]["doc_path"], "d2.md")
        self.assertEqual(res["results"][0]["bm25_rank"], 1)

    # 7. Zero-lexical-overlap semantic recall succeeds via Int8 Vector & Hybrid RRF when BM25 gets 0 hits
    def test_07_zero_lexical_overlap_semantic_recall(self) -> None:
        corpus = self.tmp / "corpus"
        self._write("corpus/wb.md", "# Calibration\n\nApply white_balance and color_match to minimize ciede2000 deltaE.\n")
        self._write("corpus/vram.md", "# GPU Guard\n\nCheck nvidia-smi before running 8188 and 8806 to avoid OOM.\n")
        self._write("corpus/relight.md", "# Compositing\n\nRun relight with ambient_blend and contact_boost over BiRefNet matte.\n")
        self._write("corpus/proxy.md", "# Tunnel\n\nFix TcpHang hang inside LocalProxy and sing-box 18080.\n")
        eng = hs.HybridSearchEngine(self.tmp / "idx.db")
        eng.index_directories([corpus])

        cases = [
            ("衣服发黄偏暖怎么拉齐", "wb.md", "c_wb_color_cast"),
            ("防止把显卡撑爆", "vram.md", "c_vram_oom_guard"),
            ("去黑边消除贴纸感", "relight.md", "c_edge_halo_relight"),
            ("突然断网打不开外网", "proxy.md", "c_proxy_disconnect"),
        ]
        for query, expected_doc, expected_cid in cases:
            bm = eng.search(query, mode="bm25", top=4)
            vc = eng.search(query, mode="vector", top=4)
            hy = eng.search(query, mode="hybrid", top=4)

            # Strict zero literal overlap -> Pure BM25 finds nothing!
            self.assertEqual(bm["result_count"], 0, f"Expected 0 BM25 hits for zero-overlap query: {query}")
            self.assertEqual(vc["results"][0]["doc_path"], expected_doc, f"Vector missed {query}")
            self.assertEqual(hy["results"][0]["doc_path"], expected_doc, f"Hybrid missed {query}")
            cids = [c["id"] for c in hy["results"][0]["matched_concepts"]]
            self.assertIn(expected_cid, cids)

    # 8. Hybrid RRF strictly outperforms BOTH Pure BM25 and Pure Vector on mixed suite
    def test_08_rrf_fusion_beats_single_paths(self) -> None:
        corpus = self.tmp / "corpus"
        # Doc 1: pure technical English (zero Chinese overlap with symptom query)
        self._write("corpus/color.md", "# Color Science\n\nwhite_balance color_match ciede2000 deltaE neutral_spread.\n")
        # Doc 2: pure technical English VRAM doc
        self._write("corpus/gpu.md", "# GPU Mutex\n\nnvidia-smi 8188 8806 8807 vram oom guard.\n")
        # Doc 3: rare unique error code buried with unrelated domain filler (tests exact BM25 rescue over noisy vector)
        self._write(
            "corpus/err_exact.md",
            "# Incident Log\n\n"
            + ("General server maintenance routine note alpha beta gamma delta epsilon zeta. " * 6)
            + "Exact kernel panic code ERR_9941_ZX triggered during boot.\n",
        )
        # Doc 4: distractor with lots of overlapping generic maintenance words + concept noise
        self._write(
            "corpus/distractor.md",
            "# Incident Log Maintenance\n\n"
            "General server maintenance routine note alpha beta gamma delta epsilon zeta kernel panic boot.\n",
        )
        # Doc 5: both literal keyword AND concept match (RRF boosts above single-signal docs)
        self._write(
            "corpus/proxy_both.md",
            "# Proxy Recovery\n\nLocalProxy sing-box ProxyRouter TcpHang recovery for code PX772.\n",
        )
        self._write(
            "corpus/proxy_lit_only.md",
            "# Unrelated Ticket\n\nTicket PX772 mentioned once in billing ledger.\n",
        )
        self._write(
            "corpus/proxy_sem_only.md",
            "# Network Overview\n\nLocalProxy sing-box ProxyRouter TcpHang 18080 9090 clash.\n",
        )

        eng = hs.HybridSearchEngine(self.tmp / "idx.db")
        eng.index_directories([corpus])

        suite = [
            {"id": "T1", "query": "衣服发黄偏暖怎么拉齐", "category": "zero_overlap", "expected_doc_patterns": ["color.md"]},
            {"id": "T2", "query": "防止显存不够把显卡撑爆", "category": "zero_overlap", "expected_doc_patterns": ["gpu.md"]},
            {"id": "T3", "query": "ERR_9941_ZX", "category": "exact_literal", "expected_doc_patterns": ["err_exact.md"]},
            {"id": "T4", "query": "突然断网连不上 PX772", "category": "zero_overlap", "expected_doc_patterns": ["proxy_both.md"]},
        ]
        rep = hs.evaluate_engine(eng, queries=suite, top_k=5)
        bm_mrr = rep["summary"]["modes"]["bm25"]["mrr_at_5"]
        vc_mrr = rep["summary"]["modes"]["vector"]["mrr_at_5"]
        hy_mrr = rep["summary"]["modes"]["hybrid"]["mrr_at_5"]

        self.assertGreater(hy_mrr, bm_mrr, f"Hybrid ({hy_mrr}) must beat BM25 ({bm_mrr})")
        self.assertGreater(hy_mrr, vc_mrr, f"Hybrid ({hy_mrr}) must beat Vector ({vc_mrr})")
        self.assertEqual(hy_mrr, 1.0)

    # 9. Complete explainability fields in every search result
    def test_09_rrf_explainability_fields_complete(self) -> None:
        corpus = self.tmp / "corpus"
        self._write("corpus/doc.md", "# Highlight Fix\n\nUse rawpy 16-bit highlight_rolloff to avoid 死白.\n")
        eng = hs.HybridSearchEngine(self.tmp / "idx.db")
        eng.index_directories([corpus])

        res = eng.search("高光死白 rawpy", mode="hybrid", top=5)
        self.assertEqual(res["result_count"], 1)
        hit = res["results"][0]
        for key in (
            "rank", "chunk_id", "doc_path", "doc_title", "section_title",
            "line_start", "line_end", "score", "rrf_score",
            "bm25_rank", "bm25_score", "vec_rank", "vec_score",
            "title_rank", "title_score", "matched_concepts", "matched_terms", "snippet",
        ):
            self.assertIn(key, hit)
        self.assertEqual(hit["bm25_rank"], 1)
        self.assertEqual(hit["vec_rank"], 1)
        self.assertGreater(hit["rrf_score"], 0.0)
        self.assertTrue(hit["matched_concepts"])
        self.assertTrue(hit["snippet"])

    # 10. Leaf-heading concept weighting avoids file-title hijacking
    def test_10_title_and_section_boost_without_hijacking(self) -> None:
        corpus = self.tmp / "corpus"
        self._write(
            "corpus/audio_manual.md",
            "# 音频、Matrix 与耳机 · 技术手册\n\n"
            "## 安装包下载记录\n\n"
            "Downloaded setup zip file size 15 MB checksum verified on Tuesday.\n\n"
            "## Windows 主音量滑块对 VAIO→Matrix 路由无效\n\n"
            "Must adjust dBGain directly via VB-Audio Matrix VAIO routing because system slider cannot change speaker volume.\n",
        )
        eng = hs.HybridSearchEngine(self.tmp / "idx.db")
        eng.index_directories([corpus])

        res = eng.search("右下角喇叭条拉不动外放大小", mode="hybrid", top=2, max_per_doc=2)
        self.assertGreaterEqual(res["result_count"], 1)
        self.assertIn("主音量滑块", res["results"][0]["section_title"])

    # 11. NTFS Junction / ReparsePoint and symlinks are strictly skipped
    def test_11_reparse_point_and_symlink_skipped(self) -> None:
        outside = self.tmp / "outside_secret_zone"
        outside.mkdir()
        (outside / "leaked.md").write_text("# Outside\n\nFORBIDDEN_OUTSIDE_TOKEN_999\n", encoding="utf-8")

        corpus = self.tmp / "corpus"
        corpus.mkdir()
        (corpus / "legit.md").write_text("# Legit\n\nSafe internal documentation.\n", encoding="utf-8")

        junction_path = corpus / "evil_junction"
        junction_created = False
        if os.name == "nt":
            proc = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(junction_path), str(outside)],
                capture_output=True,
                text=True,
            )
            junction_created = proc.returncode == 0 and junction_path.exists()

        eng = hs.HybridSearchEngine(self.tmp / "idx.db")
        summary = eng.index_directories([corpus])
        self.assertEqual(summary["total_docs"], 1)
        if junction_created:
            self.assertGreaterEqual(summary["scan_stats"]["skipped_reparse"], 1)

        # Verify outside file never entered DB
        res = eng.search("FORBIDDEN_OUTSIDE_TOKEN_999", mode="hybrid", top=5)
        self.assertEqual(res["result_count"], 0)

        # Also test POSIX/simulated reparse attribute directly via lstat mock
        fake_st = mock.MagicMock()
        fake_st.st_mode = 0o100644
        fake_st.st_file_attributes = hs.FILE_ATTRIBUTE_REPARSE_POINT
        with mock.patch("os.lstat", return_value=fake_st):
            self.assertTrue(hs.is_reparse_or_symlink(corpus / "legit.md"))

    # 12. Sensitive files (.env, *.key, *.pem, auth.token, *secret*, *credential*) are strictly skipped
    def test_12_sensitive_files_skipped(self) -> None:
        corpus = self.tmp / "corpus"
        self._write("corpus/good.md", "# Safe Guide\n\nNormal public guide.\n")
        self._write("corpus/.env", "API_KEY=SUPER_SECRET_ENV\n")
        self._write("corpus/.env.production", "DB_PASS=PROD_SECRET\n")
        self._write("corpus/auth.token", "tok_abcdef123456\n")
        fake_pem_hdr = "-----" + "BEGIN PRIVATE KEY" + "-----\n"
        self._write("corpus/private.key", fake_pem_hdr)
        self._write("corpus/cert.pem", "-----BEGIN CERTIFICATE-----\n")
        self._write("corpus/my_secret_notes.md", "SECRET_BODY_SHOULD_NOT_INDEX\n")
        self._write("corpus/api_token.txt", "TOKEN_BODY_SHOULD_NOT_INDEX\n")
        self._write("corpus/db_credentials.md", "CRED_BODY_SHOULD_NOT_INDEX\n")

        eng = hs.HybridSearchEngine(self.tmp / "idx.db")
        summary = eng.index_directories([corpus])
        self.assertEqual(summary["total_docs"], 1)
        self.assertEqual(summary["scan_stats"]["skipped_sensitive"], 8)
        for forbidden in ("SUPER_SECRET_ENV", "SECRET_BODY_SHOULD_NOT_INDEX", "CRED_BODY_SHOULD_NOT_INDEX"):
            self.assertEqual(eng.search(forbidden, mode="bm25")["result_count"], 0)

    # 13. Incremental index skips unchanged files (mtime_ns + size), updates modified, deletes removed
    def test_13_incremental_index_skip_update_and_delete(self) -> None:
        corpus = self.tmp / "corpus"
        f1 = self._write("corpus/one.md", "# One\n\nAlpha initial body.\n")
        f2 = self._write("corpus/two.md", "# Two\n\nBeta initial body.\n")
        f3 = self._write("corpus/three.md", "# Three\n\nGamma initial body.\n")
        eng = hs.HybridSearchEngine(self.tmp / "idx.db")

        r1 = eng.index_directories([corpus])
        self.assertEqual(r1["indexed_files"], 3)
        self.assertFalse(r1["incremental_noop"])

        # Second run: zero changes -> pure no-op
        r2 = eng.index_directories([corpus])
        self.assertEqual(r2["indexed_files"], 0)
        self.assertEqual(r2["skipped_files"], 3)
        self.assertTrue(r2["incremental_noop"])

        # Modify f2 (change content & size) and delete f3
        time.sleep(0.02)
        f2.write_text("# Two Updated\n\nBeta updated UNIQUE_DELTA_9988 body.\n", encoding="utf-8")
        f3.unlink()

        r3 = eng.index_directories([corpus])
        self.assertEqual(r3["indexed_files"], 1)
        self.assertEqual(r3["skipped_files"], 1)
        self.assertEqual(r3["removed_files"], 1)
        self.assertEqual(r3["total_docs"], 2)

        self.assertEqual(eng.search("UNIQUE_DELTA_9988", mode="bm25")["result_count"], 1)
        self.assertEqual(eng.search("Gamma", mode="bm25")["result_count"], 0)

    # 14. Privacy redaction strips Windows/Unix user paths, emails, and tokens
    def test_14_privacy_redaction_user_paths_emails_tokens(self) -> None:
        p1 = _fake_win_path("test_alice", "Documents", "a.md")
        p2 = _fake_win_path("test_bob", "secret.txt")
        fake_ghp = "ghp_" + "1234567890ABCDEFGHIJ123456"
        fake_bearer = " ".join(["Bearer", "syn_demo_tok_" + "0123456789abcdef"])
        raw = (
            f"Path1 {p1} and {p2} "
            "and /home/alice/notes.md contact bob.smith@example.org "
            f"token {fake_ghp} {fake_bearer}"
        )
        clean = hs.sanitize_text(raw)
        self.assertNotIn("test_alice", clean)
        self.assertNotIn("test_bob", clean)
        self.assertNotIn("/home/alice", clean)
        self.assertNotIn("bob.smith@example.org", clean)
        self.assertNotIn("ghp_1234567890", clean)
        self.assertNotIn("syn_demo_tok_", clean)
        self.assertIn("<USER_HOME>", clean)
        self.assertIn("<EMAIL_REDACTED>", clean)
        self.assertIn("<TOKEN_REDACTED>", clean)

    # 15. Deep blue-gray HTML report: zero #000000, zero external CDN, zero setInterval, valid inline SVG
    def test_15_html_theme_no_pure_black_no_cdn_no_setinterval(self) -> None:
        corpus = self.tmp / "corpus"
        self._write("corpus/a.md", "# CR2\n\nwhite_balance highlight_rolloff 16-bit.\n")
        eng = hs.HybridSearchEngine(self.tmp / "idx.db")
        eng.index_directories([corpus])
        rep = hs.evaluate_engine(
            eng,
            queries=[{"id": "Q1", "query": "衣服发黄", "category": "zero_overlap", "expected_doc_patterns": ["a.md"]}],
        )
        html_out = hs.render_eval_html(rep)

        self.assertIn("#0f172a", html_out)
        self.assertIn("#162033", html_out)
        self.assertIn("#1e293b", html_out)
        self.assertIn("<svg", html_out)
        self.assertNotRegex(html_out.lower(), r"#000000\b|#000\b|rgb\s*\(\s*0\s*,\s*0\s*,\s*0\s*\)")
        self.assertNotIn("setInterval", html_out)
        self.assertNotRegex(html_out.lower(), r"<(?:script|link|img)[^>]+(?:src|href)\s*=\s*['\"]https?://")
        self.assertNotRegex(html_out.lower(), r"@import\s+url\s*\(\s*['\"]?https?://")

    # 16. HTML XSS escaping & absolute path/email redaction
    def test_16_html_xss_escaping_and_path_redaction(self) -> None:
        corpus = self.tmp / "corpus"
        fake_priv = _fake_win_path("test_alice", "Private", "notes.md")
        fake_x = _fake_win_path("test_alice", "x")
        xss_doc = (
            '# <script>alert("xss1")</script>\n\n'
            '## "><img src=x onerror=alert(2)>\n\n'
            f'Look at {fake_priv} or mail user1@example.com with white_balance.\n'
        )
        self._write("corpus/xss.md", xss_doc)
        eng = hs.HybridSearchEngine(self.tmp / "idx.db")
        eng.index_directories([corpus])
        rep = hs.evaluate_engine(
            eng,
            queries=[
                {
                    "id": "QX",
                    "query": '<script>alert("q")</script> 衣服发黄',
                    "category": "zero_overlap",
                    "intent": f'Test <img src=x onerror=alert(3)> {fake_x} user2@example.org',
                    "expected_doc_patterns": ["xss.md"],
                }
            ],
        )
        html_out = hs.render_eval_html(rep)
        self.assertNotIn("<script>", html_out)
        self.assertNotIn("<img ", html_out)
        self.assertIn("&lt;script&gt;", html_out)
        self.assertIn("&lt;img src=x onerror=alert(3)&gt;", html_out)
        self.assertNotIn("test_alice", html_out)
        self.assertNotIn("user1@example.com", html_out)
        self.assertNotIn("user2@example.org", html_out)

    # 17. Real CLI subprocess smoke tests & error exit codes
    def test_17_cli_index_search_eval_exit_codes(self) -> None:
        corpus = self.tmp / "corpus"
        self._write("corpus/net.md", "# Proxy\n\nProxyRouter LocalProxy sing-box TcpHang fix.\n")
        db = self.tmp / "cli.db"
        html_p = self.tmp / "eval.html"
        json_p = self.tmp / "eval.json"
        q_p = self.tmp / "queries.json"
        q_p.write_text(
            json.dumps([{"id": "C1", "query": "反重力突然连不上网", "category": "zero_overlap", "expected_doc_patterns": ["net.md"]}]),
            encoding="utf-8",
        )

        script = str(TOOL_DIR / "hybrid_search.py")
        py = sys.executable

        p_idx = subprocess.run([py, "-B", script, "index", str(corpus), "--db", str(db), "--json"], capture_output=True, text=True)
        self.assertEqual(p_idx.returncode, 0, p_idx.stderr)
        idx_data = json.loads(p_idx.stdout)
        self.assertEqual(idx_data["total_docs"], 1)

        for mode in ("hybrid", "bm25", "vector"):
            p_s = subprocess.run([py, "-B", script, "search", "反重力突然连不上网", "--mode", mode, "--db", str(db), "--json"], capture_output=True, text=True)
            self.assertEqual(p_s.returncode, 0, p_s.stderr)
            s_data = json.loads(p_s.stdout)
            self.assertEqual(s_data["mode"], mode)

        p_ev = subprocess.run(
            [py, "-B", script, "eval", "--db", str(db), "--queries", str(q_p), "--html", str(html_p), "--json-out", str(json_p), "--json"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_ev.returncode, 0, p_ev.stderr)
        self.assertTrue(html_p.exists())
        self.assertTrue(json_p.exists())

        # Non-zero exit code on missing root & missing DB
        p_bad1 = subprocess.run([py, "-B", script, "index", str(self.tmp / "does_not_exist"), "--db", str(db)], capture_output=True, text=True)
        self.assertNotEqual(p_bad1.returncode, 0)
        p_bad2 = subprocess.run([py, "-B", script, "search", "hello", "--db", str(self.tmp / "missing.db")], capture_output=True, text=True)
        self.assertNotEqual(p_bad2.returncode, 0)

    # 18. Orthogonal rotation matrix preserves norms & inner products exactly
    def test_18_orthogonal_rotation_preserves_inner_products(self) -> None:
        vk = hs.VectorKernel(num_concepts=48)
        rt_r = vk.rotation.T @ vk.rotation
        err_orth = float(np.max(np.abs(rt_r - np.eye(hs.VECTOR_DIM, dtype=np.float32))))
        self.assertLess(err_orth, 1e-4)

        # Concept basis orthogonality
        cb = vk.concept_basis
        gram = cb @ cb.T
        err_cb = float(np.max(np.abs(gram - np.eye(cb.shape[0], dtype=np.float32))))
        self.assertLess(err_cb, 1e-4)

    # 19. Per-document diversity cap (max_per_doc) prevents mega-doc flooding
    def test_19_max_per_doc_diversity_cap(self) -> None:
        corpus = self.tmp / "corpus"
        mega = "\n\n".join(f"## Sec {i}\n\nLocalProxy sing-box ProxyRouter TcpHang detail section {i}." for i in range(6))
        self._write("corpus/mega.md", "# Mega\n\n" + mega + "\n")
        self._write("corpus/other.md", "# Other\n\nLocalProxy sing-box ProxyRouter TcpHang concise note.\n")
        eng = hs.HybridSearchEngine(self.tmp / "idx.db")
        eng.index_directories([corpus])

        capped = eng.search("LocalProxy sing-box", mode="hybrid", top=5, max_per_doc=2)
        mega_cnt = sum(1 for r in capped["results"] if r["doc_path"] == "mega.md")
        other_cnt = sum(1 for r in capped["results"] if r["doc_path"] == "other.md")
        self.assertLessEqual(mega_cnt, 2)
        self.assertEqual(other_cnt, 1)

        uncapped = eng.search("LocalProxy sing-box", mode="hybrid", top=6, max_per_doc=0)
        mega_uncapped = sum(1 for r in uncapped["results"] if r["doc_path"] == "mega.md")
        self.assertGreaterEqual(mega_uncapped, 4)

    # 20. Empty directory & stopword-only query edge cases handled cleanly
    def test_20_empty_query_and_empty_dir_edge_cases(self) -> None:
        empty_dir = self.tmp / "empty"
        empty_dir.mkdir()
        eng = hs.HybridSearchEngine(self.tmp / "empty.db")
        summary = eng.index_directories([empty_dir])
        self.assertEqual(summary["total_docs"], 0)
        self.assertEqual(summary["total_chunks"], 0)

        for q in ("", "   ", "的 了 是 怎么", "!!!???"):
            res = eng.search(q, mode="hybrid", top=5)
            self.assertEqual(res["result_count"], 0)

    # 21. [HS-CONF-01] Oversized single-file & binary NUL-byte bomb skipped without OOM
    def test_21_security_oversize_and_binary_nul_bomb_skipped(self) -> None:
        corpus = self.tmp / "corpus"
        self._write("corpus/normal.md", "# Clean Doc\n\nLegitimate documentation body.\n")
        big_p = self._write("corpus/oversize_log.txt", "A" * 12000)
        bin_p = corpus / "masquerade_binary.md"
        bin_p.write_bytes(b"# Fake Markdown\n\x00\x00BINARY_BOMB_PAYLOAD_9182\x00\xff")

        with mock.patch.object(hs, "MAX_INDEX_FILE_BYTES", 4096):
            discovered, d_stats = hs.safe_discover_files([corpus], max_file_bytes=4096)
            self.assertEqual(d_stats["skipped_oversize"], 1)
            self.assertTrue(all(item[2] != big_p for item in discovered))

            eng = hs.HybridSearchEngine(self.tmp / "safe.db")
            summary = eng.index_directories([corpus])
            self.assertEqual(summary["total_docs"], 1)
            self.assertGreaterEqual(summary["scan_stats"]["skipped_binary"], 1)
            self.assertEqual(eng.search("BINARY_BOMB_PAYLOAD_9182", mode="bm25")["result_count"], 0)
            self.assertEqual(eng.search("Legitimate documentation", mode="bm25")["result_count"], 1)

    # 22. [HS-CONF-02] CamelCase *Token* / *Secret*, multi-suffix *.env.*, and secret config dirs skipped without false positives
    def test_22_security_sensitive_camelcase_tokens_multidot_env_and_secret_dirs(self) -> None:
        corpus = self.tmp / "corpus"
        # Secret files & directories that previously bypassed SENSITIVE_NAME_RE / SKIP_DIR_NAMES
        self._write("corpus/githubToken.txt", "CAMEL_TOKEN_LEAK_111\n")
        self._write("corpus/authToken2.md", "NUMBERED_TOKEN_LEAK_222\n")
        self._write("corpus/clientSecret.txt", "CAMEL_SECRET_LEAK_333\n")
        self._write("corpus/dbPassword.md", "CAMEL_PASS_LEAK_444\n")
        self._write("corpus/prod.env.txt", "MULTIDOT_ENV_LEAK_555\n")
        self._write("corpus/server.key.md", "MULTIDOT_KEY_LEAK_666\n")
        syn_ssh = ".s" + "sh"
        syn_aws = ".a" + "ws"
        self._write(f"corpus/{syn_ssh}/config_notes.txt", "SSH_DIR_LEAK_777\n")
        self._write(f"corpus/{syn_aws}/profile_notes.md", "AWS_DIR_LEAK_888\n")
        # Legitimate technical files that must NOT be false-positively blocked
        self._write("corpus/tokenize_guide.md", "# Tokenizer Architecture\n\nSubword tokenize pipeline details.\n")
        self._write("corpus/monkey_patch.md", "# Monkey Patching\n\nUnit test mock guidelines.\n")

        eng = hs.HybridSearchEngine(self.tmp / "sec.db")
        summary = eng.index_directories([corpus])
        self.assertEqual(summary["total_docs"], 2)
        self.assertEqual(summary["scan_stats"]["skipped_sensitive"], 6)
        for leak in (
            "CAMEL_TOKEN_LEAK_111",
            "NUMBERED_TOKEN_LEAK_222",
            "CAMEL_SECRET_LEAK_333",
            "MULTIDOT_ENV_LEAK_555",
            "SSH_DIR_LEAK_777",
            "AWS_DIR_LEAK_888",
        ):
            self.assertEqual(eng.search(leak, mode="bm25")["result_count"], 0)
        self.assertEqual(eng.search("Tokenizer Architecture", mode="bm25")["result_count"], 1)
        self.assertEqual(eng.search("Monkey Patching", mode="bm25")["result_count"], 1)

    # 23. [HS-CONF-03] Read-only SQLite search connection (mode=ro), >33k SQL bind batching & hostile query syntax safety
    def test_23_security_sqlite_readonly_search_and_huge_query_batching(self) -> None:
        corpus = self.tmp / "corpus"
        vocab_filler = " ".join(f"termx{i}" for i in range(1400))
        self._write("corpus/big_vocab.md", f"# Vocab\n\n{vocab_filler}\n")
        self._write("corpus/needle.md", "# Needle\n\nCritical marker RARE_NEEDLE_7788 found here.\n")

        db = self.tmp / "ro_test.db"
        eng = hs.HybridSearchEngine(db)
        eng.index_directories([corpus], chunk_chars=50000)

        # 1) Verify _connect_ro opens strictly in read-only mode
        conn_ro = eng._connect_ro()
        try:
            with self.assertRaises(sqlite3.OperationalError):
                conn_ro.execute("DELETE FROM documents")
        finally:
            conn_ro.close()

        # 2) Query exceeding SQLite's 32,766 bind-variable limit -> zero OperationalError via batched IN (...)
        corpus33k = self.tmp / "corpus33k"
        vocab33k = " ".join(f"tk{i}" for i in range(33500))
        self._write("corpus33k/big33k.md", f"# Big33k\n\n{vocab33k}\n")
        self._write("corpus33k/needle33k.md", "# Needle33k\n\nCritical marker RARE_NEEDLE_7788 found here.\n")
        db33k = self.tmp / "ro_33k.db"
        eng33k = hs.HybridSearchEngine(db33k)
        eng33k.index_directories([corpus33k], chunk_chars=400000)

        huge_query = "RARE_NEEDLE_7788 " + vocab33k
        with mock.patch.object(hs, "MAX_QUERY_UNIQUE_TERMS", 40000):
            res = eng33k.search(huge_query, mode="bm25", top=5)
        self.assertEqual(res["result_count"], 2)
        self.assertCountEqual([r["doc_path"] for r in res["results"]], ["big33k.md", "needle33k.md"])

        # 3) Hostile FTS5 / SQL metacharacters & NUL bytes never throw OperationalError
        hostile_q = 'RARE_NEEDLE_7788 "unclosed NEAR(10) OR * ^ ); DROP TABLE chunks;-- \x00'
        res_hostile = eng.search(hostile_q, mode="hybrid", top=3)
        self.assertGreaterEqual(res_hostile["result_count"], 1)
        self.assertEqual(res_hostile["results"][0]["doc_path"], "needle.md")

    # 24. [HS-CONF-03] Refuses overwriting non-SQLite source files as --db and protects eval inputs from --html/--json-out
    def test_24_security_refuses_non_sqlite_db_and_eval_input_overwrite(self) -> None:
        corpus = self.tmp / "corpus"
        doc_p = self._write("corpus/important.md", "# Important Source\n\nNever clobber this Markdown file.\n")
        doc_before = doc_p.read_bytes()

        script = str(TOOL_DIR / "hybrid_search.py")
        # 1) --db pointing to an existing Markdown file -> Exit 2, Markdown untouched
        p_bad_db = subprocess.run(
            [sys.executable, "-B", script, "index", str(corpus), "--db", str(doc_p)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_bad_db.returncode, 2)
        self.assertEqual(doc_p.read_bytes(), doc_before)

        # 2) Build valid DB, then attempt eval --queries q.json --html q.json and --json-out db -> Exit 2, inputs untouched
        db = self.tmp / "valid.db"
        hs.HybridSearchEngine(db).index_directories([corpus])
        db_before = db.read_bytes()

        q_p = self.tmp / "eval_queries.json"
        q_p.write_text(
            json.dumps([{"id": "Q1", "query": "Important Source", "category": "exact_literal", "expected_doc_patterns": ["important.md"]}]),
            encoding="utf-8",
        )
        q_before = q_p.read_bytes()

        p_ow_q = subprocess.run(
            [sys.executable, "-B", script, "eval", "--db", str(db), "--queries", str(q_p), "--html", str(q_p)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_ow_q.returncode, 2)
        self.assertEqual(q_p.read_bytes(), q_before)

        p_ow_db = subprocess.run(
            [sys.executable, "-B", script, "eval", "--db", str(db), "--queries", str(q_p), "--json-out", str(db)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_ow_db.returncode, 2)
        self.assertEqual(db.read_bytes(), db_before)

    # 25. [HS-CONF-03] Blocks symlink / NTFS Junction write-through on --db, --html, and --json-out
    def test_25_security_db_and_eval_output_reparse_point_blocked(self) -> None:
        outside = self.tmp / "outside_target"
        outside.mkdir()
        corpus = self.tmp / "corpus"
        self._write("corpus/a.md", "# Safe\n\nProxyRouter sing-box.\n")
        db_ok = self.tmp / "ok.db"
        hs.HybridSearchEngine(db_ok).index_directories([corpus])

        script = str(TOOL_DIR / "hybrid_search.py")
        if os.name == "nt":
            junc = self.tmp / "out_junc"
            mk = subprocess.run(["cmd", "/c", "mklink", "/J", str(junc), str(outside)], capture_output=True, text=True)
            if mk.returncode == 0 and junc.exists():
                p_db = subprocess.run(
                    [sys.executable, "-B", script, "index", str(corpus), "--db", str(junc / "escaped.db")],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(p_db.returncode, 2)
                self.assertFalse((outside / "escaped.db").exists())

                p_html = subprocess.run(
                    [sys.executable, "-B", script, "eval", "--db", str(db_ok), "--html", str(junc / "escaped.html")],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(p_html.returncode, 2)
                self.assertFalse((outside / "escaped.html").exists())


    def test_version_flag(self) -> None:
        self.assertEqual(hs.__version__, "1.0.0")
        proc = subprocess.run(
            [sys.executable, "-B", str(REPO_DIR / "hybrid_search.py"), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("1.0.0", proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
