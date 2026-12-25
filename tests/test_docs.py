"""Runs the Python examples of every documentation page, in order and in one namespace per page."""
import glob
import os
import re

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PAGES = [os.path.join(ROOT, "README.md"), *sorted(glob.glob(os.path.join(ROOT, "docs", "*.md")))]


def code(page):
    with open(page, encoding="utf-8") as f:
        return "\n".join(re.findall(r"^```python\n(.*?)^```", f.read(), re.M | re.S))


@pytest.mark.parametrize("page", [p for p in PAGES if code(p)], ids=os.path.basename)
def test_examples(page, meshes, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    exec(compile(code(page).replace("path/to/collision_meshes", meshes), page, "exec"), {})


@pytest.mark.parametrize("page", PAGES, ids=os.path.basename)
def test_links(page):
    with open(page, encoding="utf-8") as f:
        targets = re.findall(r"\]\((?!https?:)([^)\s]+)\)", f.read())
    for t in targets:
        path, _, anchor = t.partition("#")
        full = os.path.normpath(os.path.join(os.path.dirname(page), path)) if path else page
        assert os.path.exists(full), t
        if anchor:
            with open(full, encoding="utf-8") as f:
                heads = re.findall(r"^#+ (.+)$", f.read(), re.M)
            assert anchor in [re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in heads], t
