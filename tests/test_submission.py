"""Release guards for hand-edited numbers and the Springer project."""

import tempfile
import unittest
from pathlib import Path

from build_paper import PAPER, check_bibliography, check_lncs, check_pagination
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
        source = r"Xeon 8573C, $10^{-6}$, \cite{sample2020}, \url{https://example.com/2027}"
        self.assertEqual(render(source, {}, {}), source)
        for stray in (r" 99\% cost saving", r" $N=500$", " 10,000 draws"):
            with self.subTest(value=stray), self.assertRaisesRegex(ValueError, "untagged integer"):
                render(source + stray, {}, {})

    def test_author_and_springer_sources(self):
        source = (PAPER / "main.tex").read_text()
        check_lncs(source)
        with self.assertRaises(ValueError):
            check_lncs(source.replace("Bo Xiao", "B. Xiao"))
        with self.assertRaises(ValueError):
            check_lncs(source.replace("splncs04", "plain"))

    def test_pagination_and_words(self):
        check_pagination("A complete sentence.\fPage two.\f", 2)
        for text in ("A frag-\fment.\f", "One page.\f", "A frag\u2010\fment.\f"):
            with self.assertRaises(ValueError):
                check_pagination(text, 2)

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
