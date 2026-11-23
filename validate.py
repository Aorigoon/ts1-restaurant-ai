#!/usr/bin/env python3
"""Validate the notebook + train.py WITHOUT torch (syntax-check only).

- Notebook JSON parses and has the nbformat 4 structure.
- Every code cell compiles (IPython `!`/`%` lines stripped first — they are
  shell escapes, not Python).
- train.py compiles.
- Every train.py CELL section is present in the notebook.
"""
import json
import os
import py_compile
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "notebook", "table_detect_train.ipynb")
TRAIN_PY = os.path.join(HERE, "train.py")

failures = []


def check(name, ok, detail=""):
    print(f"[{'OK ' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        failures.append(name)


def strip_ipython(source):
    """Drop shell-escape / magic lines so the rest compiles as Python."""
    out = []
    for line in source.splitlines():
        if line.lstrip().startswith(("!", "%")):
            continue
        out.append(line)
    return "\n".join(out)


def main():
    with open(NB) as f:
        nb = json.load(f)
    check("notebook JSON parses", True)
    check("nbformat == 4", nb.get("nbformat") == 4)
    cells = nb["cells"]
    check("has cells", len(cells) > 0, f"({len(cells)} cells)")
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    md_cells = [c for c in cells if c["cell_type"] == "markdown"]
    print(f"      {len(code_cells)} code cells, {len(md_cells)} markdown cells")

    # Compile every code cell.
    with tempfile.TemporaryDirectory() as td:
        for i, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            path = os.path.join(td, f"cell_{i:02d}.py")
            with open(path, "w") as f:
                f.write(strip_ipython(src))
            try:
                py_compile.compile(path, doraise=True)
            except py_compile.PyCompileError as e:
                check(f"code cell {i} compiles", False, str(e))
                continue
            check(f"code cell {i} compiles", True)
        # Also compile the concatenation of all code cells in order:
        # catches nothing about runtime, but proves the file is one
        # coherent Python program (same as train.py minus main()).
        all_src = "\n\n".join(
            strip_ipython("".join(c["source"])) for c in code_cells)
        path = os.path.join(td, "all_cells.py")
        with open(path, "w") as f:
            f.write(all_src)
        try:
            py_compile.compile(path, doraise=True)
            check("all code cells concatenated compile", True)
        except py_compile.PyCompileError as e:
            check("all code cells concatenated compile", False, str(e))

    try:
        py_compile.compile(TRAIN_PY, doraise=True)
        check("train.py compiles", True)
    except py_compile.PyCompileError as e:
        check("train.py compiles", False, str(e))

    # Every train.py CELL section must appear in the notebook.
    with open(TRAIN_PY) as f:
        train_src = f.read()
    nb_src = "\n".join("".join(c["source"]) for c in code_cells)
    for name in re.findall(r"^# --- CELL: (\w+) ---$", train_src,
                           flags=re.M):
        if name == "main":
            continue  # main() is intentionally notebook-only-excluded
        # Check a distinctive definition from each section is present.
        markers = {
            "config": "COCO_CAT_TO_CLASS",
            "data": "def prepare_coco",
            "dataset": "class CocoDetDataset",
            "model": "class TableDetector",
            "fcos": "def fcos_loss",
            "train": "def train(cfg",
        }
        check(f"section '{name}' present in notebook",
              markers[name] in nb_src)

    print()
    if failures:
        print(f"VALIDATION FAILED: {len(failures)} failure(s): {failures}")
        sys.exit(1)
    print("ALL VALIDATION CHECKS PASSED")


if __name__ == "__main__":
    main()
