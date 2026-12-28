"""Check the documentation site against the house rules.

Covers the required files, the two-state theme (light/dark, system default),
English-only pages, the minimal visual system (no gradients or shadows),
overlay scrollbars, generated API coverage, workflow wiring and README links.

Usage: python scripts/check_site.py   (exit 0 when everything holds)
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from gen_api import PACKAGES, parse_mbti

DOCS = ROOT / "docs"
PAGES = [DOCS / "index.html", DOCS / "guide.html", DOCS / "lab.html", DOCS / "api.html"]
REQUIRED = [
    "docs/index.html",
    "docs/guide.html",
    "docs/lab.html",
    "docs/api.html",
    "docs/assets/base.css",
    "docs/assets/home.css",
    "docs/assets/page.css",
    "docs/assets/site.js",
    "docs/assets/lab.js",
    "docs/assets/api.js",
    "docs/assets/logo.svg",
    "docs/assets/logo-light.svg",
    "scripts/gen_api.py",
    "scripts/check_snippets.py",
    "scripts/check_site.py",
    ".github/workflows/docs.yml",
]
errors = []


def fail(message):
    errors.append(message)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def strip_css_comments(css):
    return re.sub(r"/\*.*?\*/", "", css, flags=re.S)


def remove_supports(css, at_rule):
    """Remove every top-level @supports block whose prelude mentions at_rule."""
    out, pos = [], 0
    for m in re.finditer(r"@supports\s+([^{]+)\{", css):
        if at_rule not in m.group(1):
            continue
        depth, i = 1, m.end()
        while i < len(css) and depth:
            if css[i] == "{":
                depth += 1
            elif css[i] == "}":
                depth -= 1
            i += 1
        out.append(css[pos:m.start()])
        pos = i
    out.append(css[pos:])
    return "".join(out)


def check_files_and_css():
    for rel in REQUIRED:
        if not (ROOT / rel).is_file():
            fail(f"missing required file: {rel}")
    css_files = sorted((DOCS / "assets").glob("*.css"))
    css = "\n".join(strip_css_comments(p.read_text(encoding="utf-8")) for p in css_files)
    # Two themes only, both defined through tokens.
    if ':root' not in css or 'html[data-theme="dark"]' not in css:
        fail("CSS: expected :root (light) and html[data-theme=\"dark\"] token blocks")
    if css.count("--bg:") < 2 or css.count("--ink:") < 2:
        fail("CSS: both themes must define --bg and --ink")
    # Scrollbar: custom webkit rules, standard properties only as fallback.
    if "::-webkit-scrollbar" not in css:
        fail("CSS: no custom webkit scrollbar rules")
    outside = remove_supports(css, "not selector(::-webkit-scrollbar)")
    for prop in ("scrollbar-width", "scrollbar-color"):
        if re.search(rf"\b{prop}\s*:", outside):
            fail(f"CSS: {prop} is set outside @supports not selector(::-webkit-scrollbar)")
    # Plain Page restraint: no gradients, no shadows, no filters.
    for pattern, label in (
        (r"(?:linear|radial|conic)-gradient\s*\(", "a gradient"),
        (r"box-shadow\s*:", "a box-shadow"),
        (r"text-shadow\s*:", "a text-shadow"),
    ):
        if re.search(pattern, css):
            fail(f"CSS: the Plain Page system forbids {label}")
    # Motion can be disabled.
    if "prefers-reduced-motion" not in css:
        fail("CSS: prefers-reduced-motion guard missing")
    if "user-select:text" not in css.replace(" ", ""):
        fail("CSS: code blocks should opt back into selection (user-select:text)")
    if "--mono" not in css:
        fail("CSS: monospace token missing")


def check_theme_js():
    js = read("docs/assets/site.js")
    for needle, why in [
        ("moongl.theme", "theme persistence key"),
        ("prefers-color-scheme: dark", "system preference lookup"),
        ("matchMedia", "system preference lookup"),
        ("localStorage", "persisted choice"),
        ("dataset.theme", "theme attribute"),
        ("[data-theme-toggle]", "toggle hook"),
    ]:
        if needle not in js:
            fail(f"site.js: missing {why} ({needle})")
    for banned, why in [
        ("navigator.languages", "language detection"),
        ("Intl.DateTimeFormat", "time-based scheduling"),
        ("getHours", "clock-based switching"),
        ("moongl.lang", "language persistence"),
    ]:
        if banned in js:
            fail(f"site.js: forbidden {why} ({banned})")
    if "requestAnimationFrame" in js or "setInterval" in js:
        fail("site.js: theme switching must be event driven, not timed")


def check_page(path):
    rel = path.relative_to(ROOT).as_posix()
    text = path.read_text(encoding="utf-8")
    name = path.name
    if not re.search(r'<html\b[^>]*\blang="en"', text):
        fail(f'{rel}: <html lang="en"> missing')
    if "<title" not in text:
        fail(f"{rel}: no <title>")
    if 'name="description"' not in text:
        fail(f"{rel}: no meta description")
    if 'name="viewport"' not in text:
        fail(f"{rel}: no viewport meta")
    if 'name="color-scheme"' not in text:
        fail(f"{rel}: no color-scheme meta")
    if 'rel="icon"' not in text or "assets/logo.svg" not in text:
        fail(f"{rel}: favicon must point at assets/logo.svg")
    if "fonts.googleapis.com" not in text:
        fail(f"{rel}: Google Fonts link missing")
    if 'href="assets/base.css"' not in text:
        fail(f"{rel}: base.css missing")
    if 'src="assets/site.js"' not in text:
        fail(f"{rel}: site.js missing")
    # One English page set only: no bilingual attributes, no language switch.
    for banned in ("data-zh", 'lang="zh"', "hreflang", "moongl.lang", "语言切换", "中文"):
        if banned in text:
            fail(f"{rel}: must be English-only, found {banned!r}")
    # Theme boot script runs before paint and follows the system by default.
    if "prefers-color-scheme: dark" not in text or "localStorage.getItem" not in text:
        fail(f"{rel}: inline theme boot script missing")
    if text.count("data-theme-toggle") != 1:
        fail(f"{rel}: expected exactly one theme toggle button")
    # Header: consistent navigation with the current page marked.
    header = re.search(r"<header>.*?</header>", text, re.S)
    if not header:
        fail(f"{rel}: no header")
    else:
        h = header.group(0)
        for target in ("index.html", "guide.html", "lab.html", "api.html"):
            if f'href="{target}"' not in h:
                fail(f"{rel}: header missing {target}")
        if "github.com/moonbitstack/moongl" not in h:
            fail(f"{rel}: header missing GitHub link")
        if f'class="on" href="{name}"' not in h:
            fail(f"{rel}: current page is not marked active in the header")
    # Page-scoped assets.
    if name == "index.html" and 'href="assets/home.css"' not in text:
        fail(f"{rel}: home.css missing")
    if name in ("guide.html", "lab.html", "api.html") and 'href="assets/page.css"' not in text:
        fail(f"{rel}: page.css missing")
    if name == "lab.html" and 'src="assets/lab.js"' not in text:
        fail(f"{rel}: lab.js missing")
    if name == "api.html" and 'src="assets/api.js"' not in text:
        fail(f"{rel}: api.js missing")
    # Local references resolve.
    for m in re.finditer(r'(?:href|src)="([^"]+)"', text):
        u = m.group(1)
        if u.startswith(("http://", "https://", "data:", "mailto:")) or u.startswith("#"):
            continue
        target = u.split("#")[0].split("?")[0]
        if not target:
            continue
        if not (path.parent / target).exists():
            fail(f"{rel}: broken local reference {u}")
    # In-page anchors resolve.
    ids = set(re.findall(r'\bid="([^"]+)"', text))
    for m in re.finditer(r'href="#([^"]+)"', text):
        if m.group(1) not in ids:
            fail(f"{rel}: anchor #{m.group(1)} has no target")
    # Scripts are local.
    for m in re.finditer(r'<script[^>]*\bsrc="([^"]+)"', text):
        if m.group(1).startswith(("http://", "https://")):
            fail(f"{rel}: external script {m.group(1)}")
    for bad in ("CHANGE-ME", "TODO", "Lorem ipsum"):
        if bad in text:
            fail(f"{rel}: placeholder {bad!r} left on the page")


def check_api():
    api = read("docs/api.html")
    for pkg_path, _folder, pkg_id, _role, mbti_rel in PACKAGES:
        entries = parse_mbti(read(mbti_rel))
        marker = f'<section class="api-pkg" id="{pkg_id}"'
        start = api.find(marker)
        if start < 0:
            fail(f"api.html: package section {pkg_id} missing")
            continue
        end = api.find("</section>", start)
        block = api[start:end]
        items = re.findall(r'class="api-item"[^>]*data-name="([^"]+)"', block)
        declared = [e["name"].lower() for e in entries]
        missing = [n for n in declared if n not in items]
        if missing:
            fail(f"api.html: {pkg_path} missing entries: {', '.join(missing[:8])}")
        if len(items) != len(declared):
            fail(f"api.html: {pkg_path} lists {len(items)} entries, mbti declares {len(declared)}")
        if f'data-pkg="{pkg_path}"' not in block:
            fail(f"api.html: {pkg_path} section does not name its package")
    for needle in ('id="api-filter"', 'id="api-count"', 'id="api-empty"'):
        if needle not in api:
            fail(f"api.html: missing {needle}")


def check_wiring():
    docs_wf = read(".github/workflows/docs.yml")
    for needle in (
        "name: Docs",
        "ubuntu-26.04",
        "actions/checkout@v7",
        "actions/configure-pages@v6",
        "actions/upload-pages-artifact@v5",
        "actions/deploy-pages@v5",
        "python3 scripts/gen_api.py",
        "git diff --exit-code docs/api.html",
        "python3 scripts/check_snippets.py",
        "python3 scripts/check_site.py",
        "path: docs",
    ):
        if needle not in docs_wf:
            fail(f".github/workflows/docs.yml: missing {needle!r}")
    if "gh-pages" in docs_wf:
        fail(".github/workflows/docs.yml: deploy via the Pages workflow, not a gh-pages branch")
    ci = read(".github/workflows/ci.yml")
    for needle in (
        "moon check --target all",
        "moon build --target all",
        "moon test --target all",
        "python3 scripts/gen_api.py",
        "python3 scripts/check_snippets.py",
        "python3 scripts/check_site.py",
    ):
        if needle not in ci:
            fail(f".github/workflows/ci.yml: missing {needle!r}")
    if "src/examples/" not in read(".moonignore"):
        fail(".moonignore: src/examples/ must not ship")
    readme = read("README.md")
    for needle in (
        "https://moonbitstack.github.io/moongl/",
        "https://moonbitstack.github.io/moongl/guide.html",
        "https://moonbitstack.github.io/moongl/lab.html",
        "https://moonbitstack.github.io/moongl/api.html",
        "https://mooncakes.io/docs/moonbitstack/moongl",
    ):
        if needle not in readme:
            fail(f"README.md: missing entry link {needle}")
    for bad in ("data-zh", "moongl.lang"):
        if bad in readme:
            fail(f"README.md: forbidden {bad!r}")


def main():
    check_files_and_css()
    for page in PAGES:
        if page.is_file():
            check_page(page)
    check_api()
    check_theme_js()
    check_wiring()
    if errors:
        print("site check failed:")
        for error in errors:
            print("  -", error)
        return 1
    print(
        f"site check passed: {len(PAGES)} pages, "
        f"{len(list((DOCS / 'assets').glob('*')))} assets, "
        "API entries verified against mbti files, two themes, English only"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
