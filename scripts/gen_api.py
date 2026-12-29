"""Generate docs/api.html from the package interfaces (`pkg.generated.mbti`),
the `///` doc comments in the sources, and stamp the docs version into pages.

Usage: python scripts/gen_api.py
"""

from __future__ import annotations

import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"

PACKAGES = [
    ("moonbitstack/moongl", "", "moongl", "Umbrella package: re-exports the graph containers, message-passing trait, GNN layers, samplers and AutoGL helpers.", "src/pkg.generated.mbti"),
    ("moonbitstack/moongl/data", "data", "data", "Graph containers (CSR/COO, heterogeneous, hypergraph, temporal, geometric, padded batches), positional encodings, datasets and link metrics.", "src/data/pkg.generated.mbti"),
    ("moonbitstack/moongl/mp", "mp", "mp", "MessagePassing contract, differentiable scatter operators and PNA aggregation.", "src/mp/pkg.generated.mbti"),
    ("moonbitstack/moongl/sample", "sample", "sample", "Neighbour, ClusterGCN, GraphSAINT, negative-edge and episodic samplers.", "src/sample/pkg.generated.mbti"),
    ("moonbitstack/moongl/nn", "nn", "nn", "The GNN layer zoo: GCN family, SAGE, GAT/GATv2, GIN/GINE, PNA, hypergraph, relational, HGT, GPS, 3D equivariant and pooling layers, KG scorers and GnnExplainer.", "src/nn/pkg.generated.mbti"),
    ("moonbitstack/moongl/auto", "auto", "auto", "AutoGL helpers: feature selection, GIN epsilon PSO, TPE-ASHA tuning, ensemble and few-shot meta-learning.", "src/auto/pkg.generated.mbti"),
    ("moonbitstack/moongl/laws", "laws", "laws", "CSR, self-loop, fan-out, cluster, batch, hyperedge and EGNN dimension invariants proved with `moon prove`.", "src/laws/pkg.generated.mbti"),
]


def parse_mbti(text: str) -> list[dict]:
    """Split an mbti file into public declarations.

    Every entry has `kind`, `name` and the full signature text `sig`. Implementation
    blocks (`pub impl`) are skipped; they are implied by the type sections.
    """
    lines = text.splitlines()
    entries: list[dict] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped.startswith("pub"):
            i += 1
            continue
        if stripped.startswith("pub impl"):
            i += 1
            continue
        using = re.match(r"pub using @(\w+)\s+\{(.*)\}", stripped)
        if using:
            for item in using.group(2).split(","):
                item = item.strip()
                m = re.match(r"(type|trait)\s+(\w+)", item)
                if m:
                    entries.append({
                        "kind": "using",
                        "name": m.group(2),
                        "sig": f"pub using @{using.group(1)} {{ {m.group(1)} {m.group(2)} }}",
                    })
            i += 1
            continue
        block = [line]
        while True:
            joined = "\n".join(block)
            if joined.count("(") > joined.count(")") or joined.count("{") > joined.count("}"):
                i += 1
                if i >= len(lines):
                    break
                block.append(lines[i])
            else:
                break
        joined = "\n".join(block).rstrip()
        first = block[0].strip()
        kind = name = None
        m = re.match(r"pub(?:\([a-z]+\))?\s+fn\s+(?:\[[^\]]*\]\s+)?([\w:]+)", first)
        if m:
            kind, name = "fn", m.group(1)
        if not name:
            m = re.match(r"pub(?:\([a-z]+\))?\s+(struct|enum|suberror|trait)\s+(\w+)", first)
            if m:
                kind, name = m.group(1), m.group(2)
        if not name:
            m = re.match(r"pub\s+let\s+(\w+)", first)
            if m:
                kind, name = "let", m.group(1)
        if not name:
            m = re.match(r"pub\s+type(?:alias)?\s+(\w+)", first)
            if m:
                kind, name = "type", m.group(1)
        if name:
            entries.append({"kind": kind, "name": name, "sig": joined})
        i += 1
    return entries


DECL_RE = re.compile(
    r"^pub(?:\([a-z]+\))?\s+(?:fn\s+(?:\[[^\]]*\]\s+)?([\w:]+)|"
    r"(?:struct|enum|suberror|trait)\s+(\w+)|let\s+(\w+)|type(?:alias)?\s+(\w+))"
)


def source_files(folder: str) -> list[Path]:
    base = ROOT / "src" / folder if folder else ROOT / "src"
    return sorted(
        p for p in base.glob("*.mbt")
        if not p.name.endswith("_test.mbt") and not p.name.endswith("_wbtest.mbt")
    )


def docs_for(folder: str) -> dict[str, str]:
    """`///` doc comments in a package's sources, keyed by declaration name."""
    docs: dict[str, str] = {}
    for path in source_files(folder):
        pending: list[str] = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line.startswith("///"):
                text = line[3:].strip()
                if text == "|":
                    pending = []
                elif text:
                    pending.append(text)
                continue
            if pending:
                m = DECL_RE.match(line)
                if m:
                    name = next(g for g in m.groups() if g)
                    docs.setdefault(name, " ".join(pending))
                pending = []
    return docs


def global_docs() -> dict[str, str]:
    """Docs merged across packages so re-exports keep their description."""
    merged: dict[str, str] = {}
    for pkg in PACKAGES:
        for name, text in docs_for(pkg[1]).items():
            merged.setdefault(name, text)
    return merged


def format_doc(text: str) -> str:
    escaped = html.escape(text)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)


def read_version() -> str:
    text = (ROOT / "moon.mod").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    if not m:
        raise SystemExit("gen_api: version missing from moon.mod")
    return m.group(1)


def stamp_pages(version: str) -> int:
    """Write the module version into the hand-written pages that show it."""
    changed = 0
    for rel in ("docs/index.html", "docs/guide.html"):
        path = ROOT / rel
        if not path.exists():
            continue
        before = path.read_text(encoding="utf-8")
        after = re.sub(r"(Release<b[^>]*>)[^<]*(</b>)", rf"\g<1>{version}\g<2>", before)
        after = re.sub(r"moon add moonbitstack/moongl@[\w.\-]+", f"moon add moonbitstack/moongl@{version}", after)
        if after != before:
            path.write_text(after, encoding="utf-8", newline="\n")
            changed += 1
    return changed


def anchor(pkg_id: str, name: str, used: set[str]) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "entry"
    base = f"{pkg_id}-{slug}"
    candidate, n = base, 2
    while candidate in used:
        candidate = f"{base}-{n}"
        n += 1
    used.add(candidate)
    return candidate


def section(pkg: tuple, used: set[str], all_docs: dict[str, str]) -> tuple[str, int, int]:
    pkg_path, folder, pkg_id, role, mbti_rel = pkg
    entries = parse_mbti((ROOT / mbti_rel).read_text(encoding="utf-8"))
    local_docs = docs_for(folder)
    out = [
        f'<section class="api-pkg" id="{pkg_id}" data-pkg="{html.escape(pkg_path)}">',
        '  <div class="api-pkg-head">',
        f'    <h2>{html.escape(pkg_path)}</h2>',
        f'    <p class="role">{html.escape(role)}</p>',
        f'    <span class="count">{len(entries)} entries</span>',
        "  </div>",
    ]
    documented = 0
    for entry in entries:
        key = entry["name"].lower()
        ident = anchor(pkg_id, entry["name"], used)
        doc = local_docs.get(entry["name"]) or all_docs.get(entry["name"])
        out.extend([
            f'  <article class="api-item" id="{ident}" data-name="{html.escape(key)}">',
            f'    <span class="api-kind">{html.escape(entry["kind"])}</span>',
            f'    <pre class="api-sig">{html.escape(entry["sig"])}</pre>',
        ])
        if doc:
            documented += 1
            out.append(f'    <p class="api-doc">{format_doc(doc)}</p>')
        out.append("  </article>")
    out.append("</section>")
    return "\n".join(out), len(entries), documented


def build() -> tuple[str, int, int, int]:
    sections = []
    pills = [
        '<button class="api-pill on" type="button" data-filter-pkg="" aria-pressed="true">All</button>'
    ]
    used: set[str] = set()
    all_docs = global_docs()
    total = documented = 0
    for pkg in PACKAGES:
        text, count, have = section(pkg, used, all_docs)
        sections.append(text)
        pkg_id = pkg[2]
        pills.append(
            f'<button class="api-pill" type="button" data-filter-pkg="{pkg_id}" aria-pressed="false">{html.escape(pkg_id)}</button>'
        )
        total += count
        documented += have
    body = "\n".join(sections)
    page = (
        TEMPLATE.replace("{{SECTIONS}}", body)
        .replace("{{PILLS}}", "\n        ".join(pills))
        .replace("{{TOTAL}}", str(total))
    )
    return page, total, len(PACKAGES), documented


HEAD = """<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>API reference — moongl</title>
<meta name="description" content="Public API of moonbitstack/moongl: graph containers, message passing, samplers, GNN layers and proved laws.">
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 56 56'%3E%3Cstyle%3E@media (prefers-color-scheme:dark){.s{stroke:%23e4e7e4}.f{fill:%2352b788}}%3C/style%3E%3Cg class='s' fill='none' stroke='%231e211f' stroke-width='2.1' stroke-linecap='round'%3E%3Cpath d='M37.64 12.54 L24.29 14.67'/%3E%3Cpath d='M22.53 21.29 L28.76 26.33'/%3E%3Cpath d='M27.03 36.59 L15.01 40.92'/%3E%3C/g%3E%3Cg class='s' fill='none' stroke='%231e211f' stroke-width='2.3'%3E%3Ccircle cx='16' cy='16' r='8.4'/%3E%3Ccircle cx='37' cy='33' r='10.6'/%3E%3C/g%3E%3Cg class='f' fill='%232d6a4f'%3E%3Ccircle cx='41' cy='12' r='3.4'/%3E%3Ccircle cx='12' cy='42' r='3.2'/%3E%3C/g%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<link rel="stylesheet" href="assets/base.css">
<link rel="stylesheet" href="assets/page.css">
<script>
(function () {
  var KEY = "moongl.theme", theme;
  try {
    var nav = performance.getEntriesByType && performance.getEntriesByType("navigation")[0];
    if (nav && nav.type === "reload") sessionStorage.removeItem(KEY);
    theme = sessionStorage.getItem(KEY);
  } catch (e) {}
  if (theme !== "light" && theme !== "dark") {
    theme = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  document.documentElement.dataset.theme = theme;
  document.documentElement.classList.add("at-top");
})();
</script>
<script defer src="assets/site.js"></script>
<script defer src="assets/api.js"></script>
</head>
<body>
<a class="skip" href="#main">Skip to content</a>
<div class="wrap">
  <header>
    <a class="brand" href="index.html" aria-label="moongl home">
      <svg viewBox="0 0 56 56" aria-hidden="true">
        <g fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round">
          <path d="M37.64 12.54 L24.29 14.67"/>
          <path d="M22.53 21.29 L28.76 26.33"/>
          <path d="M27.03 36.59 L15.01 40.92"/>
        </g>
        <g fill="none" stroke="currentColor" stroke-width="1.9">
          <circle cx="16" cy="16" r="8.4"/>
          <circle cx="37" cy="33" r="10.6"/>
        </g>
        <circle cx="41" cy="12" r="3.4" fill="currentColor"/>
        <circle cx="12" cy="42" r="3.2" fill="currentColor"/>
        <circle class="pulse" cx="0" cy="0" r="2.6" fill="currentColor">
          <animateMotion dur="6s" repeatCount="indefinite" path="M41 12 L16 16 L37 33 L12 42"/>
        </circle>
      </svg>
      <b>moongl</b>
    </a>
    <div class="frame-nav">
      <nav aria-label="Primary">
        <a href="index.html">Overview</a>
        <a href="guide.html">Guide</a>
        <a href="lab.html">Lab</a>
        <a class="on" href="api.html" aria-current="page">API</a>
        <a href="https://github.com/moonbitstack/moongl" rel="noopener">GitHub <span class="arrow">↗</span></a>
      </nav>
      <div class="frame-meta">
        <span class="frame-tag">Graph neural networks · MoonBit</span>
        <button class="theme" type="button" data-theme-toggle aria-label="Switch to dark theme">Dark</button>
      </div>
    </div>
  </header>

  <main id="main" class="api-page">
    <div class="page-head">
      <div class="eyebrow">04 — API reference</div>
      <h1>Every public<em>signature.</em></h1>
      <p class="lede prose">Extracted directly from the module's <code>pkg.generated.mbti</code> files and source doc comments across all seven packages.</p>
    </div>
    <div class="api-sticky">
      <div class="api-tools">
        <input id="api-filter" type="search" placeholder="Filter by name or signature…" aria-label="Filter API entries" autocomplete="off">
        <span id="api-count">{{TOTAL}} entries</span>
      </div>
      <div class="api-pills" role="group" aria-label="Filter by package">
        {{PILLS}}
      </div>
    </div>
    <p class="api-empty" id="api-empty">No entries match this filter.</p>
"""

FOOT = """  </main>

  <footer>
    <span>moonbitstack/moongl · Apache-2.0</span>
    <span><a href="index.html">Overview</a> · <a href="guide.html">Guide</a> · <a href="lab.html">Lab</a> · <a href="https://mooncakes.io/docs/moonbitstack/moongl">mooncakes</a> · <a href="https://github.com/moonbitstack/moongl" rel="noopener">GitHub</a></span>
  </footer>
</div>
</body>
</html>
"""

TEMPLATE = HEAD + "{{SECTIONS}}\n" + FOOT


def main() -> None:
    page, total, packages, documented = build()
    out = DOCS / "api.html"
    out.write_text(page, encoding="utf-8", newline="\n")
    version = read_version()
    stamped = stamp_pages(version)
    print(
        f"wrote docs/api.html: {total} entries across {packages} packages, "
        f"{documented} documented; stamped {version} into {stamped} page(s)"
    )


if __name__ == "__main__":
    main()
