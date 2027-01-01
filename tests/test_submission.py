"""Release guards for hand-edited numbers and the Springer project."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from build_paper import (
    PAPER,
    check_bibliography,
    check_lncs,
    check_pagination,
    check_pdf_links,
    evidence_digests,
)
from paper_data import render


class SubmissionTests(unittest.TestCase):
    def test_marked_numbers_and_scientific_exponents(self):
        source = (
            "\\begin{abstract}\n"
            "\\result{TestP}{2.20\\times 10^{-4}}\n"
            "% BEGIN rows sample\nold\n% END rows sample\n"
        )
        new_rows = {"sample": ["one & two", "three & four"]}
        evidence = {"TestP": {"tex": "1.50\\times 10^{-5}"}}
        updated = render(source, new_rows, evidence)
        self.assertIn(r"\result{TestP}{1.50\times 10^{-5}}", updated)
        self.assertIn("\none & two\nthree & four\n", updated)
        self.assertEqual(render(updated, new_rows, evidence), updated)
        with self.assertRaises(ValueError):
            render(source + "untagged 5.4", new_rows, evidence)
        with self.assertRaises(ValueError):
            render(source + source, new_rows, evidence)
        with self.assertRaises(KeyError):
            render(source, new_rows, {})

    def test_untracked_integer_and_metadata(self):
        source = (
            r"Xeon 8573C, $10^{-6}$, \cite{sample2020}, \url{https://example.com/2027}"
        )
        self.assertEqual(render(source, {}, {}), source)
        for stray in (r" 99\% cost saving", r" $N=500$", " 10,000 draws"):
            with (
                self.subTest(value=stray),
                self.assertRaisesRegex(ValueError, "untagged integer"),
            ):
                render(source + stray, {}, {})

    def test_author_and_springer_sources(self):
        source = (PAPER / "main.tex").read_text()
        check_lncs(source)
        with self.assertRaises(ValueError):
            check_lncs(source.replace("Bo Xiao", "B. Xiao"))
        with self.assertRaises(ValueError):
            check_lncs(source.replace("splncs04", "plain"))

    def test_evidence_fingerprints_reject_changed_or_missing_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            results = root / "results"
            results.mkdir()
            (root / "docs").mkdir()
            for name in ("paired_results", "split_sensitivity"):
                (root / "docs" / (name + ".md")).write_text("test")
            for name in (
                "figure_data",
                "statistics",
                "split_sensitivity",
                "archive_checks",
            ):
                (results / f"wasa_{name}.json").write_text("{}")
            sample = results / "sample.json"
            sample.write_text("[1,2]")
            digest = hashlib.sha256(sample.read_bytes()).hexdigest()
            manifest = results / "paper_metrics.json"
            manifest.write_text(json.dumps({"source_sha256": {sample.name: digest}}))
            original = evidence_digests(root)
            self.assertEqual(original["source_files"], 1)
            self.assertEqual(len(original["report_sha256"]), 7)
            (results / "wasa_statistics.json").write_text('{"changed": true}')
            self.assertNotEqual(original, evidence_digests(root))
            sample.write_text("[1,3]")
            with self.assertRaisesRegex(ValueError, "experiment input differs"):
                evidence_digests(root)
            sample.unlink()
            with self.assertRaisesRegex(ValueError, "expected an input"):
                evidence_digests(root)
            manifest.write_text(
                json.dumps({"source_sha256": {"../docs/paired_results.md": digest}})
            )
            with self.assertRaisesRegex(ValueError, "expected an input"):
                evidence_digests(root)
            manifest.write_text(json.dumps({"source_sha256": {}}))
            with self.assertRaisesRegex(ValueError, "empty source manifest"):
                evidence_digests(root)

    def test_pagination_and_words(self):
        check_pagination("A complete sentence.\fPage two.\f", 2)
        for text in ("A frag-\fment.\f", "One page.\f", "A frag\u2010\fment.\f"):
            with self.assertRaises(ValueError):
                check_pagination(text, 2)

    def test_embedded_links_match_the_code_and_bibliography(self):
        source = r"\url{https://example.com/path}"
        one = r"\doi{10.1/link}"
        listing = "12 Annotation https://doi.org/10.1/link\n" * 2
        links = listing + "11 Annotation https://example.com/path\n"
        self.assertEqual(len(check_pdf_links(source, one, links)), 2)
        with self.assertRaisesRegex(ValueError, "PDF link destinations"):
            check_pdf_links(source, one, listing)
        with self.assertRaisesRegex(ValueError, "PDF link destinations"):
            check_pdf_links(source, one, links + "1 Annotation https://example.com/other\n")

    def test_rendered_citations_and_identifiers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            tex = path / "main.tex"
            bib = path / "references.bib"
            bbl = path / "main.bbl"
            tex.write_text(r"\cite{a,b}")
            bib.write_text(
                "@article{a, doi = {10.0/abc}, pages = {1--3}}\n@book{b, year = {2020}}"
            )
            bbl.write_text(r"\bibitem{a}\doi{10.0/abc}\bibitem{b}")
            check_bibliography(path)
            tex.write_text(r"\cite{b,a}")
            with self.assertRaises(ValueError):
                check_bibliography(path)
            tex.write_text(r"\cite{a,b}")
            bbl.write_text(r"\bibitem{a}\bibitem{b}")
            with self.assertRaises(ValueError):
                check_bibliography(path)


if __name__ == "__main__":
    unittest.main()
