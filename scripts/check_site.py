"""Check the documentation site against the house rules.

Covers required files, the two-state theme (light/dark, system default, session
choice via sessionStorage), English-only pages, the Plain Page restraints (no
gradients or shadows, no single-sided border with a radius), custom scrollbars
and the copy guard, generated API coverage and doc comments, doc version
stamps, the compiled lab engine wiring and README links.

Usage: python scripts/check_site.py   (exit 0 when everything holds)
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from gen_api import PACKAGES, docs_for, global_docs, parse_mbti, read_version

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
    "docs/assets/home-topo.js",
    "docs/assets/lab.js",
    "docs/assets/api.js",
    "docs/assets/engine-client.js",
    "docs/assets/engine-worker.js",
    "docs/assets/logo.svg",
    "docs/assets/logo-light.svg",
    "src/examples/browser/main.mbt",
    "src/examples/browser/moon.pkg",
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
    """Remove every @supports block whose prelude mentions at_rule."""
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
    # The shipped marks are static: same geometry as the header mark, no pulse.
    for rel, ink in (("docs/assets/logo.svg", "#1b1b19"), ("docs/assets/logo-light.svg", "#e9e8e3")):
        if not (ROOT / rel).is_file():
            continue
        svg = read(rel)
        if 'viewBox="0 0 56 56"' not in svg:
            fail(f"{rel}: unexpected viewBox")
        if ink not in svg:
            fail(f"{rel}: missing ink colour {ink}")
        for banned in ("<animate", "animateMotion", 'class="pulse"', "@keyframes"):
            if banned in svg:
                fail(f"{rel}: static mark must not animate ({banned})")
        if svg.count("<circle") != 4:
            fail(f"{rel}: static mark expects two rings and two dots")
    css_files = sorted((DOCS / "assets").glob("*.css"))
    css = "\n".join(strip_css_comments(p.read_text(encoding="utf-8")) for p in css_files)
    compact = css.replace(" ", "").replace("\n", "")
    # Two themes only, both defined through tokens.
    if ":root" not in css or 'html[data-theme="dark"]' not in css:
        fail('CSS: expected :root (light) and html[data-theme="dark"] token blocks')
    if css.count("--bg:") < 2 or css.count("--ink:") < 2:
        fail("CSS: both themes must define --bg and --ink")
    # Scrollbars: custom on every scroller, standard properties only as fallback.
    if "::-webkit-scrollbar" not in css or "html.at-top" not in css:
        fail("CSS: missing custom webkit scrollbar rules (html.at-top thumb state)")
    outside = remove_supports(css, "not selector(::-webkit-scrollbar)")
    for prop in ("scrollbar-width", "scrollbar-color"):
        if re.search(rf"\b{prop}\s*:", outside):
            fail(f"CSS: {prop} is set outside @supports not selector(::-webkit-scrollbar)")
    # Plain Page restraint: no gradients, shadows or filters.
    for pattern, label in (
        (r"(?:linear|radial|conic)-gradient\s*\(", "a gradient"),
        (r"box-shadow\s*:", "a box-shadow"),
        (r"text-shadow\s*:", "a text-shadow"),
    ):
        if re.search(pattern, css):
            fail(f"CSS: the Plain Page system forbids {label}")
    # Copy guard, drag guard, ligature guard.
    for needle, why in (
        ("user-select:none", "copy guard on the page"),
        ("user-select:text", "code selection exception"),
        ("-webkit-user-drag:none", "drag guard"),
        ("font-variant-ligatures:no-contextual", "ligature cut-off"),
        ("prefers-reduced-motion", "reduced-motion guard"),
        ("color-mix(", "modern colour mixing"),
    ):
        if needle not in compact:
            fail(f"CSS: missing {why} ({needle})")
    # A one-sided colour bar must never carry a radius.
    for sel, decl in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        if re.search(r"border-(?:left|top)\s*:", decl) and re.search(r"border-radius\s*:", decl):
            radii = re.findall(r"border-radius\s*:\s*([^;]+)", decl)
            if any(not re.fullmatch(r"\s*0(?:px|rem|em|%)?\s*", r) for r in radii):
                fail(f"CSS: one-sided border with radius on '{sel.strip()[:60]}'")
    # Grids never let long code blow out a column.
    if "grid-template-columns: 1fr" in css.replace("\n", " "):
        fail("CSS: use minmax(0, 1fr) for grid columns")


def check_theme_js():
    js = read("docs/assets/site.js")
    for needle, why in [
        ("moongl.theme", "theme session key"),
        ("sessionStorage", "session-scoped persisted choice"),
        ("prefers-color-scheme: dark", "system preference lookup"),
        ("matchMedia", "system preference lookup"),
        ("dataset.theme", "theme attribute"),
        ("[data-theme-toggle]", "toggle hook"),
        ("at-top", "scrollbar resting state"),
        ("scrollY", "scroll position check"),
        ("dragstart", "drag guard"),
        ("ctrlKey", "select-all guard"),
        ("metaKey", "select-all guard"),
    ]:
        if needle not in js:
            fail(f"site.js: missing {why} ({needle})")
    for banned, why in [
        ("localStorage", "cross-refresh persistence"),
        ("navigator.languages", "language detection"),
        ("Intl.DateTimeFormat", "time-based scheduling"),
        ("getHours", "clock-based switching"),
        ("moongl.lang", "language persistence"),
        ("setInterval", "timed behaviour"),
        ("requestAnimationFrame", "timed behaviour"),
    ]:
        if banned in js:
            fail(f"site.js: forbidden {why} ({banned})")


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
    if 'rel="icon"' not in text or "data:image/svg+xml," not in text:
        fail(f"{rel}: favicon must be an inline SVG data URI")
    elif "xmlns='http://www.w3.org/2000/svg'" not in text:
        fail(f"{rel}: favicon data URI must carry xmlns in single quotes")
    # The header mark animates its pulse; the pulse circle sits at (0, 0)
    # because animateMotion adds the path on top of its own coordinates.
    if 'class="pulse" cx="0" cy="0"' not in text:
        fail(f"{rel}: header pulse must be positioned at (0, 0) for animateMotion")
    if 'animateMotion dur="6s" repeatCount="indefinite" path="M41 12 L16 16 L37 33 L12 42"' not in text:
        fail(f"{rel}: header pulse path missing")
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
    for needle, why in (
        ("sessionStorage.getItem", "session-scoped theme boot"),
        ("prefers-color-scheme: dark", "system preference lookup"),
        ("dataset.theme", "theme boot assignment"),
        ('classList.add("at-top")', "scrollbar rest state"),
    ):
        if needle not in text:
            fail(f"{rel}: inline theme boot missing {why}")
    if "localStorage" in text:
        fail(f"{rel}: theme choice must not persist across refresh (localStorage found)")
    if text.count("data-theme-toggle") != 1:
        fail(f"{rel}: expected exactly one theme toggle button")
    # Skip link.
    if 'class="skip" href="#main"' not in text or 'id="main"' not in text:
        fail(f"{rel}: skip link or #main target missing")
    # Header: Corner-Anchored Gallery Frame with brand mark, nav and theme toggle.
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
        if f'class="on" href="{name}"' not in h or 'aria-current="page"' not in h:
            fail(f"{rel}: current page is not marked active in the header")
        if 'class="frame-nav"' not in h or 'class="frame-meta"' not in h:
            fail(f"{rel}: header must use the Corner-Anchored Gallery Frame layout")
        if re.search(r"<nav\b[^>]*>.*?data-theme-toggle.*?</nav>", h, re.S):
            fail(f"{rel}: theme toggle must sit outside <nav>")
    # Footer: repository entry required on every page.
    footer = re.search(r"<footer>.*?</footer>", text, re.S)
    if not footer or "github.com/moonbitstack/moongl" not in footer.group(0):
        fail(f"{rel}: footer missing GitHub repository link")
    # Page-scoped assets.
    if name == "index.html":
        if 'href="assets/home.css"' not in text:
            fail(f"{rel}: home.css missing")
        if 'type="module" src="assets/home-topo.js"' not in text:
            fail(f"{rel}: home-topo.js module missing")
        for num, heading in (
            ("01", "Live topology"),
            ("02", "What is inside"),
            ("03", "Quick start"),
            ("04", "Numerical invariants"),
            ("05", "Explore"),
        ):
            if f'<span class="num">{num}</span><h2>{heading}</h2>' not in text:
                fail(f"{rel}: missing section {num} {heading}")
    if name in ("guide.html", "lab.html", "api.html") and 'href="assets/page.css"' not in text:
        fail(f"{rel}: page.css missing")
    if "Instrument+Serif" in text or "Instrument Serif" in text:
        fail(f"{rel}: Instrument Serif must not be used")
    for banned_copy in ("PyTorch", "pytorch", "CI regenerates"):
        if banned_copy in text:
            fail(f"{rel}: forbidden copy {banned_copy!r} found")
    if name == "lab.html":
        if 'type="module" src="assets/lab.js"' not in text:
            fail(f"{rel}: lab.js module missing")
        if 'src="assets/engine-client.js"' in text:
            fail(f"{rel}: lab.js imports the engine client; no extra script tag")
    if name == "api.html" and 'src="assets/api.js"' not in text:
        fail(f"{rel}: api.js missing")
    if name == "guide.html":
        blocks = text.count('<pre data-lang="mbt">')
        outs = text.count('<p class="out">')
        if blocks == 0 or outs != blocks:
            fail(f"{rel}: every guide snippet needs a real Output line ({blocks} blocks, {outs} outputs)")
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
    # Docs version stamped from moon.mod, never typed by hand.
    version = read_version()
    for m in re.finditer(r"moonbitstack/moongl@([\w.\-]+)", text):
        if m.group(1) != version:
            fail(f"{rel}: install command pins {m.group(1)}, moon.mod says {version}")
    if name == "index.html" and not re.search(rf"Release<b[^>]*>{re.escape(version)}</b>", text):
        fail(f"{rel}: Release stamp does not match moon.mod version {version}")


def check_api():
    api = read("docs/api.html")
    all_docs = global_docs()
    total = 0
    documented_total = 0
    for pkg_path, folder, pkg_id, _role, mbti_rel in PACKAGES:
        entries = parse_mbti(read(mbti_rel))
        local = docs_for(folder)
        expected_docs = sum(
            1 for e in entries
            if (local.get(e["name"]) or all_docs.get(e["name"]))
        )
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
        got_docs = block.count('class="api-doc"')
        if got_docs != expected_docs:
            fail(f"api.html: {pkg_path} has {got_docs} doc notes, sources provide {expected_docs}")
        total += len(entries)
        documented_total += expected_docs
    for needle in ('id="api-filter"', 'id="api-count"', 'id="api-empty"', 'class="api-pills"', 'class="api-sticky"'):
        if needle not in api:
            fail(f"api.html: missing {needle}")
    if f'id="api-count">{total} entries<' not in api:
        fail(f"api.html: api-count does not show {total} entries")
    if documented_total == 0:
        fail("api.html: no /// doc comments reached the API reference")


def check_wiring():
    docs_wf = read(".github/workflows/docs.yml")
    for needle in (
        "name: Docs",
        "ubuntu-26.04",
        "actions/checkout@v7",
        "moon build --target js --release src/examples/browser",
        "docs/engine/moongl.js",
        "python3 scripts/gen_api.py",
        "git diff --exit-code docs/",
        "python3 scripts/check_snippets.py",
        "python3 scripts/check_site.py",
        "actions/configure-pages@v6",
        "actions/upload-pages-artifact@v5",
        "actions/deploy-pages@v5",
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
        "moon build --target js --release src/examples/browser",
        "python3 scripts/gen_api.py",
        "git diff --exit-code docs/",
        "python3 scripts/check_snippets.py",
        "python3 scripts/check_site.py",
    ):
        if needle not in ci:
            fail(f".github/workflows/ci.yml: missing {needle!r}")
    if "docs/engine/" not in read(".gitignore").splitlines():
        fail(".gitignore: docs/engine/ must be ignored (built engine is not committed)")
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
    if 'src="docs/assets/logo.svg"' not in readme:
        fail("README.md: static mark missing above the title")
    # Both the lab and homepage specimen must consume the compiled engine.
    lab_js = read("docs/assets/lab.js")
    if 'from "./engine-client.js"' not in lab_js:
        fail("lab.js: must call the compiled engine through engine-client.js")
    if "scatter_mean" in lab_js or "scatter_softmax" in lab_js:
        fail("lab.js: message-passing maths belongs to the MoonBit engine, not the page")
    home_js = read("docs/assets/home-topo.js")
    if 'from "./engine-client.js"' not in home_js:
        fail("home-topo.js: must call the compiled engine through engine-client.js")
    if "scatter_mean" in home_js or "scatter_softmax" in home_js:
        fail("home-topo.js: message-passing maths belongs to the MoonBit engine, not the page")
    engine = read("src/examples/browser/main.mbt")
    for needle in ("export_name", "set_preset", "GraphData::new", "to_csr", "scatter_mean", "scatter_softmax"):
        if needle not in engine:
            fail(f"src/examples/browser/main.mbt: missing {needle!r}")
    worker = read("docs/assets/engine-worker.js")
    if "../engine/moongl.js" not in worker:
        fail("engine-worker.js: must import ../engine/moongl.js")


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
        "API entries and doc notes verified against mbti + /// comments, "
        "two themes, English only, compiled lab engine"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
