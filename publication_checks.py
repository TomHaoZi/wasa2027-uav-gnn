"""Standard-library checks shared by the numerical pipeline and ZIP builder."""

from __future__ import annotations

import hashlib
import json
import re


def render(text, tables, vals):
    """Update tagged quantities while leaving author-edited prose untouched."""
    for name, lines in tables.items():
        start = f"% BEGIN rows {name}\n"
        end = f"% END rows {name}"
        if text.count(start) != 1 or text.count(end) != 1:
            raise ValueError(f"missing or duplicate row markers for {name}")
        before, rest = text.split(start)
        _, after = rest.split(end)
        text = before + start + "\n".join(lines) + "\n" + end + after
    pattern = r"\\result\{(\w+)\}\{(?:[^{}]|\{[^{}]*\})*\}"

    def update(match):
        name = match[1]
        return r"\result{" + name + "}{" + vals[name]["tex"] + "}"

    if len(re.findall(pattern, text)) != text.count(r"\result{"):
        raise ValueError("unrecognized numeric markup")
    # Exclude equation exponents, reference keys, URLs and hardware/model
    # names. Keep experimental counts and settings traceable even if they
    # have no decimal point.
    prose = re.sub(r"% BEGIN rows (\w+)\n.*?% END rows \1", "", text, flags=re.DOTALL)
    prose = re.sub(pattern, "", prose.partition(r"\begin{abstract}")[2] or prose)
    prose = re.sub(r"\\(?:cite|url|label|eqref|ref)\{[^}]*\}", "", prose)
    decimal = re.search(r"\d+\.\d+", prose)
    if decimal:
        raise ValueError("untagged decimal in manuscript prose: " + decimal[0])
    prose = re.sub(r"10\^\{[-+]?\d+\}", "", prose)
    integer = re.search(r"(?<!\w)\d{2,}(?!\w)", prose)
    if integer:
        raise ValueError("untagged integer in manuscript prose: " + integer[0])
    return re.sub(pattern, update, text)


def source_lines(tex):
    """Include each occurrence so deleting a repeated value is detectable."""
    lines = {}
    for number, line in enumerate(tex.splitlines(), 1):
        for key in re.findall(r"\\result\{(\w+)\}", line):
            lines.setdefault(key, []).append(number)
    return lines


def check_numbers(tex, metrics):
    """Verify both the printed values and the locations of their source tags."""
    if render(tex, metrics["latex_table_rows"], metrics["quantities"]) != tex:
        raise ValueError("stale table or tagged number in main.tex")
    if source_lines(tex) != metrics["source_lines"]:
        raise ValueError("stale numeric tag locations. Run python paper_data.py --write")


def figure_receipt(root, pdfs, series):
    """Record the actual bytes read by the plotter and the PDFs it produced."""
    return {
        "data_sha256": hashlib.sha256(series).hexdigest(),
        "plotter_sha256": hashlib.sha256(
            (root / "plot_wasa_v5_figures.py").read_bytes()
        ).hexdigest(),
        "pdf_sha256": {
            name: hashlib.sha256(contents).hexdigest() for name, contents in pdfs.items()
        },
    }


def check_publication(root, tex, names):
    """Reject mixed builds before any paper, ZIP or release record is replaced."""
    results = root / "results"
    metrics = json.loads((results / "paper_metrics.json").read_text())
    check_numbers(tex, metrics)
    files = {name: (root / "paper" / "figures" / name).read_bytes() for name in names}
    current = figure_receipt(root, files, (results / "wasa_figure_data.json").read_bytes())
    if current["data_sha256"] != metrics["figure_data_sha256"]:
        raise ValueError("plot data differ from the numerical analysis")
    if current != json.loads((results / "wasa_figure_render.json").read_text()):
        raise ValueError("figure inputs or PDFs changed. Run python plot_wasa_v5_figures.py")
