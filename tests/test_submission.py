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
from publication_checks import (
    check_numbers,
    check_publication,
    figure_receipt,
    render,
    source_lines,
)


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

    def test_standalone_build_detects_value_row_and_marker_changes(self):
        tag = r"\result{A}{3.52}"
        tex = tag + " and " + tag + "\n% BEGIN rows b\nD & 10\n% END rows b\n"
        metrics = {
            "latex_table_rows": {"b": ["D & 10"]},
            "quantities": {"A": {"tex": "3.52"}},
            "source_lines": source_lines(tex),
        }
        check_numbers(tex, metrics)
        self.assertEqual(metrics["source_lines"], {"A": [1, 1]})
        with self.assertRaisesRegex(ValueError, "locations"):
            check_numbers(tex.replace(tag, "", 1), metrics)
        for stale in (tex.replace("3.52", "3.51"), tex.replace("10", "11")):
            with (
                self.subTest(tex=stale),
                self.assertRaisesRegex(ValueError, "stale table"),
            ):
                check_numbers(stale, metrics)

    def test_figure_inputs_cannot_be_mixed_across_releases(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            results = root / "results"
            results.mkdir()
            pdf = root / "paper" / "figures" / "sample.pdf"
            pdf.parent.mkdir(parents=True)
            pdf.write_bytes(b"vector")
            script = root / "plot_wasa_v5_figures.py"
            script.write_text("plot()")
            data = results / "wasa_figure_data.json"
            data.write_text("[3.52]")
            record = figure_receipt(root, {pdf.name: pdf.read_bytes()}, data.read_bytes())
            (results / "wasa_figure_render.json").write_text(json.dumps(record))
            metrics = {
                "latex_table_rows": {},
                "quantities": {},
                "source_lines": {},
                "figure_data_sha256": record["data_sha256"],
            }
            (results / "paper_metrics.json").write_text(json.dumps(metrics))
            check_publication(root, "paper", [pdf.name])
            for path in (data, script, pdf):
                saved = path.read_bytes()
                path.write_bytes(saved + b" ")
                with self.subTest(file=path.name), self.assertRaises(ValueError):
                    check_publication(root, "paper", [pdf.name])
                path.write_bytes(saved)
            check_publication(root, "paper", [pdf.name])

    def test_untracked_integer_and_metadata(self):
        source = r"Xeon 8573C, $10^{-6}$, \cite{sample2020}, \url{https://example.com/2027}"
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
            for name in ("paired_results", "split_sensitivity", "relative_effects"):
                (root / "docs" / (name + ".md")).write_text("test")
            for name in (
                "figure_data",
                "figure_render",
                "relative_effects",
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
            self.assertEqual(len(original["report_sha256"]), 10)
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
            bib.write_text("@article{a, doi = {10.0/abc}, pages = {1--3}}\n@book{b, year = {2020}}")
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
