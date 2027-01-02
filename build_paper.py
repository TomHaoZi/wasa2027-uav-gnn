"""Build and verify the paper directly from an isolated Overleaf ZIP extraction."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import zipfile
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

from publication_checks import check_publication

ROOT = Path(__file__).resolve().parent
PAPER = ROOT / "paper"
OUT = PAPER / "WASA2027_AeroGraph_LNCS_Overleaf.zip"
PROOFS = ROOT / "build" / "proofs"
SOURCES = ["main.tex", "references.bib", "llncs.cls", "splncs04.bst"]
FIGURES = [
    "fig1_framework",
    "fig2_scaling",
    "fig3_tts_lifetime",
    "fig4_ablation_sens",
    "fig5_realistic_multiuav",
]
# Give every source member and PDF the same normalized UTC release date.
RELEASE_DATE = datetime(2027, 1, 1, tzinfo=UTC)
ENV = {
    **os.environ,
    "SOURCE_DATE_EPOCH": str(int(RELEASE_DATE.timestamp())),
    "FORCE_SOURCE_DATE": "1",
    "TZ": "UTC",
}


def run(cwd, *cmd):
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=ENV,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        check=False,
    )
    if proc.returncode:
        raise RuntimeError(f"{cmd} failed\n{proc.stdout[-4000:]}")
    return proc.stdout


def check_lncs(tex):
    """Guard the reference class, bibliography style and original author block."""
    expected = {
        "llncs.cls": "e9894c92191fcd195eef3120a36d2f75b52030eadcbdc3ce1463179746526e6a",
        "splncs04.bst": "f36c3a17e5304a692706359aafa9de709395a085e579eb47c027095aeaa35174",
    }
    for file, digest in expected.items():
        raw = (PAPER / file).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Springer source differs from the verified v5 copy: " + file)
    if (
        not tex.startswith(r"\documentclass[runningheads,orivec]{llncs}")
        or tex.count(r"\bibliographystyle{splncs04}") != 1
    ):
        raise ValueError("unexpected class or bibliography style")
    if (
        tex.count(r"\author{") != 1
        or tex.count(r"\institute{") != 1
        or tex.count(r"\maketitle") != 1
    ):
        raise ValueError("unexpected title or author structure")
    author = tex[tex.index(r"\author{") : tex.index(r"\maketitle")].strip()
    if hashlib.sha256(author.encode()).hexdigest() != (
        "7f6e7907a5b754dae9a4fd81c533c4393fcdd6415b4f7f7351c2c7166c893216"
    ):
        raise ValueError("author or affiliation differs from the v5 submission")


def archive_bytes():
    figures = ["figures/" + f + ".pdf" for f in FIGURES]
    tex = (PAPER / "main.tex").read_text()
    check_lncs(tex)
    references = re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", tex)
    if sorted(references) != sorted(f + ".pdf" for f in FIGURES):
        raise ValueError("check the figure list in main.tex")
    if sorted(p.name for p in (PAPER / "figures").glob("*.pdf")) != sorted(references):
        raise ValueError("paper/figures and the manuscript disagree")
    check_publication(ROOT, tex, references)
    if "FINDINGS" in tex or "TODO" in tex or re.search(r"\\result\{\w+\}\{\}", tex):
        raise ValueError("unfilled manuscript section")
    labels = re.findall(r"\\label\{([^}]+)\}", tex)
    used = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
    required = {k for k in labels if k.startswith(("prop:", "eq:", "tab:", "fig:"))}
    if len(labels) != len(set(labels)) or required - used or used - set(labels):
        raise ValueError(
            f"duplicate, missing or unreferenced label: {required - used}, {used - set(labels)}"
        )
    bib = (PAPER / "references.bib").read_text()
    keys = re.findall(r"@\w+\s*\{\s*([^,\s]+),", bib)
    cites = {k.strip() for group in re.findall(r"\\cite\{([^}]+)\}", tex) for k in group.split(",")}
    if set(keys) != cites or len(keys) != len(cites):
        raise ValueError(f"duplicate, missing or uncited bibliography keys: {cites ^ set(keys)}")
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in SOURCES + figures:
            info = zipfile.ZipInfo(f, date_time=RELEASE_DATE.timetuple()[:6])
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, (PAPER / f).read_bytes())
    print(f"{len(keys)} distinct references, all cited. {len(figures)} linked figures.")
    return buf.getvalue()


def inspect_pdf(path, pages, *, figure=False):
    folder, name = path.parent, path.name
    info = run(folder, "pdfinfo", name)
    if int(re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)[1]) != pages:
        raise ValueError(f"expected {pages} pages in {path.name}\n{info}")
    fonts = run(folder, "pdffonts", name).strip().splitlines()[2:]
    if not fonts or any("Type 3" in l or l.split()[-5] != "yes" for l in fonts):
        raise ValueError(f"Type 3 or unembedded fonts in {name}")
    if len(run(folder, "pdfimages", "-list", name).strip().splitlines()) > 2:
        raise ValueError(f"unexpected raster graphic in {name}")
    if not figure:
        return
    if any("DejaVuSans" not in f for f in fonts):
        raise ValueError(f"unexpected figure font in {name}")
    xml = ElementTree.fromstring(run(folder, "pdftotext", "-bbox", name, "-"))
    page = next(xml.iterfind(".//{*}page"))
    words = page.findall(".//{*}word")
    width, height = float(page.get("width")), float(page.get("height"))
    if any(re.search(r"[\u3400-\u9fff]", w.text or "") for w in words):
        raise ValueError(f"unexpected CJK text in {name}")
    if not words:
        raise ValueError(f"no searchable figure labels in {name}")
    seen = []
    for w in words:
        x, y, x1, y1 = [float(w.get(k)) for k in ("xMin", "yMin", "xMax", "yMax")]
        if min(x, y, width - x1, height - y1) < -0.1:
            raise ValueError(f"label {w.text} extends outside {name}")
        for l, t, r, b, label in seen:
            # Poppler gives advance boxes. Allow sub-point kerning, but no
            # pair of labels with significant overlap on both axes.
            if min(x1, r) - max(x, l) > 0.5 and min(y1, b) - max(y, t) > 0.5:
                raise ValueError(f"overlapping label boxes in {name}: {w.text!r}, {label!r}")
        seen.append((x, y, x1, y1, w.text))


def check_pagination(text, pages):
    """Reject words split across page boundaries by a float or a page break."""
    body = [p.strip() for p in text.split("\f") if p.strip()]
    if len(body) != pages:
        raise ValueError("missing or empty PDF page")
    for i, page in enumerate(body[:-1], 1):
        if re.search(r"[a-zA-Z][\-\u00ad\u2010]$", page):
            raise ValueError(f"possible hyphenated word at the bottom of page {i}")


def check_bibliography(folder):
    """Check what the LNCS style actually rendered, including DOI links."""
    source = (folder / "main.tex").read_text()
    bib = (folder / "references.bib").read_text()
    output = (folder / "main.bbl").read_text()
    keys = re.findall(r"@\w+\s*\{\s*([^,\s]+),", bib)
    rendered = re.findall(r"\\bibitem\{([^}]+)\}", output)
    if sorted(rendered) != sorted(keys):
        raise ValueError("BibTeX output differs from the supplied records")
    for group in re.findall(r"\\cite\{([^}]+)\}", source):
        ids = [rendered.index(k.strip()) for k in group.split(",")]
        if sorted(set(ids)) != ids:
            raise ValueError("citation numbers out of order or repeated: " + group)
    doi = re.findall(r"\bdoi\s*=\s*\{([^{}]*)\}", bib, re.IGNORECASE)
    links = re.findall(r"\\doi\{([^}]+)\}", output)
    if sorted(links) != sorted(doi) or len(set(doi)) != len(doi):
        raise ValueError("missing or duplicate DOI")
    for pages in re.findall(r"\bpages\s*=\s*\{([^{}]*)\}", bib, re.IGNORECASE):
        span = re.fullmatch(r"(\d+)--(\d+)", pages)
        if not span or int(span[1]) >= int(span[2]):
            raise ValueError("unexpected page range: " + pages)


def compile_tex(folder):
    latex = (
        "pdflatex",
        "-no-shell-escape",
        "-halt-on-error",
        "-interaction=nonstopmode",
        "main.tex",
    )
    run(folder, *latex)
    run(folder, "bibtex", "main")
    run(folder, *latex)
    run(folder, *latex)
    log = (folder / "main.log").read_text(errors="replace")
    blg = (folder / "main.blg").read_text(errors="replace")
    issues = [
        line
        for line in re.findall(
            r"^.*(?:Warning:|LaTeX Error|undefined reference|^!|(?:Over|Under)full \\[hv]box|Missing character:|pdfTeX warning).*$",
            log,
            re.MULTILINE,
        )
        if "Package aliascnt Warning: The package is obsolete." not in line
    ]
    issues.extend(re.findall(r"^.*(?:Warning--|error message|I couldn't).*$", blg, re.MULTILINE))
    if issues:
        raise ValueError("Final TeX/BibTeX diagnostics\n" + "\n".join(issues))
    check_bibliography(folder)
    pdf = folder / "main.pdf"
    inspect_pdf(pdf, 12)
    check_pagination(run(folder, "pdftotext", "-layout", "main.pdf", "-"), 12)
    for stem in FIGURES:
        inspect_pdf(folder / "figures" / (stem + ".pdf"), 1, figure=True)
    print("12 pages. No final errors, warnings, undefined references, overfull or underfull boxes.")
    return pdf.read_bytes()


def render_proofs():
    PROOFS.mkdir(exist_ok=True, parents=True)
    run(PAPER, "pdftoppm", "-png", "-r", "200", "main.pdf", str(PROOFS / "page"))
    for stem in FIGURES:
        run(
            PAPER,
            "pdftoppm",
            "-png",
            "-singlefile",
            "-r",
            "300",
            "figures/" + stem + ".pdf",
            str(PROOFS / stem),
        )
    print("Rendered 12 pages and 5 figures in build/proofs.")


def evidence_digests(root):
    """Bind the release to raw measurements, weights and the derived reports."""
    results = root / "results"
    sources = json.loads((results / "paper_metrics.json").read_text())["source_sha256"]
    if not sources:
        raise ValueError("empty source manifest")
    for name, expected in sources.items():
        path = (results / name).resolve()
        if not path.is_relative_to(results.resolve()) or not path.is_file():
            raise ValueError("expected an input in results/: " + name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("experiment input differs from paper_metrics.json: " + name)
    reports = [
        "results/paper_metrics.json",
        "results/wasa_figure_data.json",
        "results/wasa_figure_render.json",
        "results/wasa_statistics.json",
        "results/wasa_split_sensitivity.json",
        "results/wasa_archive_checks.json",
        "results/wasa_relative_effects.json",
        "docs/relative_effects.md",
        "docs/paired_results.md",
        "docs/split_sensitivity.md",
    ]
    digests = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in reports}
    return {"source_files": len(sources), "report_sha256": digests}


def check_pdf_links(tex, bibliography, listing):
    """Compare the URI actions embedded in the PDF with the cited DOI and code URLs."""
    urls = set(re.findall(r"\\url\{([^{}]+)\}", tex))
    urls.update("https://doi.org/" + doi for doi in re.findall(r"\\doi\{([^{}]+)\}", bibliography))
    # A DOI wrapping across a line can have several annotations with the same URI.
    targets = set(re.findall(r"^\s*\d+\s+\S+\s+(\S+)\s*$", listing, re.MULTILINE))
    if not urls or urls != targets:
        raise ValueError(f"missing or unexpected PDF link destinations: {urls ^ targets}")
    return sorted(targets)


def release_receipt(folder, pdf, archive):
    """Produce a machine-readable receipt only after all release checks succeed."""
    source = (folder / "main.tex").read_text()
    bibliography = (folder / "main.bbl").read_text()
    info = run(folder, "pdfinfo", "main.pdf")
    pages = int(re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)[1])
    title = re.search(r"\\title\{([^}]+)\}", source)[1]
    metadata = {
        k: v.strip() for k, v in re.findall(r"^(Title|Author|Keywords):(.+)$", info, re.MULTILINE)
    }
    if (
        metadata.get("Title") != title
        or metadata.get("Author") != "Hao Zhong and Bo Xiao"
        or not metadata.get("Keywords")
    ):
        raise ValueError("PDF metadata and submission identity differ")
    with zipfile.ZipFile(BytesIO(archive)) as z:
        hashes = {name: hashlib.sha256(z.read(name)).hexdigest() for name in z.namelist()}
    log = (folder / "main.log").read_text(errors="replace")
    bib_log = (folder / "main.blg").read_text(errors="replace")
    findings = {
        "latex_errors": len(re.findall(r"^!|LaTeX Error", log, re.MULTILINE)),
        "bibtex_errors": len(re.findall(r"error message|I couldn't", bib_log)),
        "latex_warnings": len([l for l in re.findall(r"^.*(?:Warning:|pdfTeX warning).*$", log, re.MULTILINE) if "Package aliascnt Warning: The package is obsolete." not in l]),
        "bibtex_warnings": bib_log.count("Warning--"),
        "undefined_references": len(re.findall(r"undefined references?|undefined citations?", log)),
        "overfull_hboxes": log.count(r"Overfull \hbox"),
        "overfull_vboxes": log.count(r"Overfull \vbox"),
        "underfull_hboxes": log.count(r"Underfull \hbox"),
        "underfull_vboxes": log.count(r"Underfull \vbox"),
    }
    if any(findings.values()):
        raise ValueError(findings)
    receipt = {
        "toolchain": {
            name: run(folder, name, "--version").splitlines()[0] for name in ("pdflatex", "bibtex")
        },
        "passes": ["pdflatex", "bibtex", "pdflatex", "pdflatex"],
        "metadata": metadata,
        "final_diagnostics": findings,
        "evidence": evidence_digests(ROOT),
        "pdf_links": check_pdf_links(
            source, bibliography, run(folder, "pdfinfo", "-url", "main.pdf")
        ),
        "pages": pages,
        "bibliography_entries": bibliography.count(r"\bibitem{"),
        "figures": len(FIGURES),
        "tables": source.count(r"\begin{table}"),
        "numeric_tags": source.count(r"\result{"),
        "pdf_sha256": hashlib.sha256(pdf).hexdigest(),
        "zip_sha256": hashlib.sha256(archive).hexdigest(),
        "zip_member_sha256": hashes,
    }
    return json.dumps(receipt, indent=2, sort_keys=True) + "\n"


def build(render=False, *, check=False):
    archive = archive_bytes()
    receipt_path = ROOT / "results" / "wasa_release.json"
    if check and OUT.read_bytes() != archive:
        raise ValueError("stored Overleaf ZIP differs from the nine tracked sources")
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        with zipfile.ZipFile(BytesIO(archive)) as z:
            if z.testzip() is not None:
                raise ValueError("damaged archive")
            z.extractall(folder)
            for name in z.namelist():
                if (folder / name).read_bytes() != (PAPER / name).read_bytes():
                    raise ValueError("Overleaf source mismatch")
        pdf = compile_tex(folder)
        receipt = release_receipt(folder, pdf, archive)
        if check:
            if (PAPER / "main.pdf").read_bytes() != pdf:
                raise ValueError("stored PDF differs from a clean rebuild on this toolchain")
            if receipt_path.read_text() != receipt:
                raise ValueError("release receipt, results or build tools differ")
            print("Stored ZIP, PDF, results and release receipt agree with the clean build.")
            return
        logs = ROOT / "build" / "tex"
        logs.mkdir(exist_ok=True, parents=True)
        for name in ("main.log", "main.blg", "main.bbl"):
            (logs / name).write_bytes((folder / name).read_bytes())
    receipt_path.write_text(receipt)
    OUT.write_bytes(archive)
    (PAPER / "main.pdf").write_bytes(pdf)
    print(f"Released {len(archive)} ZIP bytes and {len(pdf)} PDF bytes from the same sources.")
    if render:
        render_proofs()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--render", action="store_true", help="render high-resolution page and figure proofs"
    )
    mode.add_argument(
        "--check", action="store_true", help="compare with the stored release without replacing it"
    )
    options = parser.parse_args()
    build(options.render, check=options.check)
