"""Static site generator for marcelolx/math GitHub Pages (docs/).

Editorial catalogue aesthetic inspired by 1337isnot1337/solved-conjectures:
warm ivory paper, Newsreader + Geist typography, hairline-ruled scannable
rows, live search + dynamic category & audit-status filtering, and full
rendered pages for every entry, track synthesis, peer review receipt, and
methodology guide.

Usage:
    uv run python -B scripts/build_site.py              # builds into docs/
    uv run python -B scripts/build_site.py --out /tmp/p # preview build
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/marcelolx/math"
SITE_URL = "https://marcelolx.github.io/math/"
SITE_TITLE = "Open Research Notebook"
SITE_SUBTITLE = (
    "Reproducible simulations, analytical benchmarks, and independently "
    "peer-reviewed findings across computational physics and engineering."
)

# Friendly short display labels for known track slugs; any future directory
# containing README.md + entries/*.md is discovered automatically with Title Case.
SHORT_CATEGORY_NAMES: dict[str, str] = {
    "rocket-combustion": "Rocket combustion",
    "plasma-nozzles": "Plasma nozzles",
    "grid-stability": "Grid stability",
}


@dataclass
class TrackInfo:
    slug: str
    short_name: str
    full_name: str
    description: str
    has_synthesis: bool
    entry_count: int = 0
    audited_count: int = 0


@dataclass
class EntryInfo:
    track: str
    track_short: str
    track_full: str
    stem: str
    num: str
    title: str
    date: str
    status_tier: str  # "full" | "partial" | "none"
    status_label: str
    audit_text: str
    review_slug: str | None
    commit_hash: str | None
    script_rel: str | None
    summary_md: str
    figure_count: int
    md_path: Path
    sort_key: tuple[str, int, str] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Helpers & Markdown -> HTML renderer (zero external dependencies)
# ---------------------------------------------------------------------------

def slugify(text: str) -> str:
    clean = re.sub(r"\$[^$]*\$", "", text)
    clean = re.sub(r"`([^`]*)`", r"\1", clean)
    clean = re.sub(r"[^a-zA-Z0-9\s-]", "", clean).strip().lower()
    clean = re.sub(r"[\s-]+", "-", clean)
    return clean or "section"


def short_cat_name(slug: str) -> str:
    if slug in SHORT_CATEGORY_NAMES:
        return SHORT_CATEGORY_NAMES[slug]
    words = slug.replace("_", "-").split("-")
    return " ".join(w.capitalize() if i == 0 else w for i, w in enumerate(words))


def get_git_short_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
        return out
    except Exception:
        return "main"


def strip_md_prefix(title: str) -> str:
    # Remove redundant leading "000 — ", "Entry 026: ", "Entry 019 — "
    t = title.strip()
    t = re.sub(r"^(?:Entry\s+)?\d{3}\s*(?:[—–:\-])\s*", "", t, flags=re.IGNORECASE)
    return t.strip()


def clean_date(raw: str) -> str:
    m = re.search(r"(\d{4}-\d{2}-\d{2})", raw)
    return m.group(1) if m else raw.strip()


def extract_summary(md_text: str) -> str:
    """Extract a crisp 2-3 sentence summary suitable for a catalogue row."""
    lines = md_text.splitlines()
    # Prefer the opening section (## 1. ...) prose paragraphs
    in_sec1 = False
    paras: list[str] = []
    cur: list[str] = []

    def flush() -> None:
        if cur:
            joined = " ".join(cur).strip()
            if joined:
                paras.append(joined)
            cur.clear()

    for line in lines:
        s = line.strip()
        if re.match(r"^##\s+1\.", s):
            in_sec1 = True
            continue
        if in_sec1 and s.startswith("## "):
            flush()
            break
        if not in_sec1:
            continue
        if not s:
            flush()
            continue
        if s.startswith(("### ", "![", "|", "```", "$$", ">", "---")):
            flush()
            continue
        if re.match(r"^(?:[-*]|\d+\.)\s+", s):
            # Include list items if lead-in ends with ':' or total prose is still short
            cur_total = sum(len(p) for p in paras) + sum(len(c) for c in cur)
            needs_items = cur_total < 240 or (paras and paras[-1].rstrip().endswith(":")) or (cur and cur[-1].rstrip().endswith(":"))
            if needs_items:
                item = re.sub(r"^(?:[-*]|\d+\.)\s+", "", s)
                cur.append(item)
            else:
                flush()
            continue
        cur.append(s)
    flush()

    text = " ".join(paras)
    # Remove markdown links keeping label text
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Replace dangling colon before sentence continuation nicely
    text = re.sub(r":\s+(?=[A-Z*`$])", ": ", text)

    if len(text) <= 360:
        return text.rstrip(":")

    # Truncate cleanly at a complete sentence boundary near 150-430 chars
    cut = text[:440]
    best = -1
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z`$*(])", cut):
        if 150 <= m.start() <= 390:
            best = m.start()
        elif best < 0 and m.start() > 120:
            best = m.start()
    if best > 0:
        return text[:best].strip().rstrip(":")
    sp = cut[:340].rfind(" ")
    return (cut[:sp] if sp > 140 else cut[:340]).rstrip(",;:") + "…"


class MarkdownRenderer:
    """Self-contained GFM + LaTeX-safe Markdown to HTML converter."""

    def __init__(
        self,
        source_file: Path,
        page_depth: int,
        out_dir: Path,
        known_entries: dict[Path, str],
        known_reviews: dict[Path, str],
        known_syntheses: dict[Path, str],
    ) -> None:
        self.source_file = source_file.resolve()
        self.prefix = "../" * page_depth
        self.out_dir = out_dir
        self.known_entries = known_entries
        self.known_reviews = known_reviews
        self.known_syntheses = known_syntheses
        self.toc: list[tuple[int, str, str]] = []
        self.used_ids: dict[str, int] = {}
        self.figures_copied: list[str] = []

    def _unique_id(self, text: str) -> str:
        base = slugify(text)
        n = self.used_ids.get(base, 0)
        self.used_ids[base] = n + 1
        return base if n == 0 else f"{base}-{n + 1}"

    def _resolve_href(self, raw_target: str) -> str:
        target = raw_target.strip()
        if not target or target.startswith(("http://", "https://", "mailto:", "#")):
            return target
        anchor = ""
        if "#" in target:
            file_part, anchor = target.split("#", 1)
            anchor = "#" + anchor
        else:
            file_part = target
        if not file_part:
            return anchor

        resolved = (self.source_file.parent / file_part).resolve()

        # Map internal docs to generated site pages
        if resolved in self.known_entries:
            return f"{self.prefix}{self.known_entries[resolved]}{anchor}"
        if resolved in self.known_reviews:
            return f"{self.prefix}{self.known_reviews[resolved]}{anchor}"
        if resolved in self.known_syntheses:
            return f"{self.prefix}{self.known_syntheses[resolved]}{anchor}"
        if resolved == (ROOT / "reviews" / "README.md").resolve():
            return f"{self.prefix}reviews/{anchor}"
        if resolved == (ROOT / "AGENTS.md").resolve():
            return f"{self.prefix}methodology/{anchor}"
        if resolved == (ROOT / "HISTORY.md").resolve():
            return f"{self.prefix}methodology/#history"
        if resolved == (ROOT / "README.md").resolve():
            return f"{self.prefix}{anchor}"

        # Track README.md -> filtered catalogue view
        for p in ROOT.iterdir():
            if p.is_dir() and resolved in (p.resolve(), (p / "README.md").resolve()):
                if (p / "entries").is_dir():
                    return f"{self.prefix}?category={p.name}"

        # Fallback to GitHub blob/tree link for scripts, JSONs, C files, etc.
        try:
            rel = resolved.relative_to(ROOT).as_posix()
            kind = "tree" if resolved.is_dir() else "blob"
            return f"{REPO_URL}/{kind}/main/{rel}{anchor}"
        except ValueError:
            return target

    def _resolve_img(self, raw_src: str) -> str:
        src = raw_src.strip()
        if src.startswith(("http://", "https://")):
            return src
        resolved = (self.source_file.parent / src).resolve()
        if resolved.exists():
            try:
                rel_parts = resolved.relative_to(ROOT).parts
                track = rel_parts[0] if len(rel_parts) > 1 else "common"
            except ValueError:
                track = "common"
            dest_rel = Path("assets") / "figures" / track / resolved.name
            dest_abs = self.out_dir / dest_rel
            dest_abs.parent.mkdir(parents=True, exist_ok=True)
            if not dest_abs.exists() or dest_abs.stat().st_size != resolved.stat().st_size:
                shutil.copy2(resolved, dest_abs)
            rel_posix = dest_rel.as_posix()
            if rel_posix not in self.figures_copied:
                self.figures_copied.append(rel_posix)
            return f"{self.prefix}{rel_posix}"
        return src

    def render_inline(self, text: str) -> str:
        # Protect code spans and math spans from markdown formatting
        tokens: list[str] = []

        def stash(val: str) -> str:
            idx = len(tokens)
            tokens.append(val)
            return f"\x00TOK{idx}\x00"

        # 1. Inline code `...`
        def repl_code(m: re.Match) -> str:
            return stash(f"<code>{html.escape(m.group(1))}</code>")

        s = re.sub(r"`([^`]+)`", repl_code, text)

        # 2. Display math $$...$$ inline
        def repl_dmath(m: re.Match) -> str:
            return stash(f'<span class="math-display">$${html.escape(m.group(1))}$$</span>')

        s = re.sub(r"\$\$(.+?)\$\$", repl_dmath, s)

        # 3. Inline math $...$ (avoid matching currency like $500 by requiring non-space edges)
        def repl_imath(m: re.Match) -> str:
            inner = m.group(1)
            return stash(f'<span class="math-inline">${html.escape(inner)}$</span>')

        s = re.sub(r"(?<!\\)\$(?!\s)([^$\n]+?)(?<!\s)\$", repl_imath, s)

        # 4. Images ![alt](src)
        def repl_img(m: re.Match) -> str:
            alt = html.escape(m.group(1))
            src = html.escape(self._resolve_img(m.group(2)))
            return stash(
                f'<figure class="md-figure"><a href="{src}" target="_blank" rel="noopener">'
                f'<img src="{src}" alt="{alt}" loading="lazy"></a>'
                + (f"<figcaption>{alt}</figcaption>" if alt else "")
                + "</figure>"
            )

        s = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", repl_img, s)

        # 5. Links [label](href)
        def repl_link(m: re.Match) -> str:
            label_raw = m.group(1)
            href = self._resolve_href(m.group(2))
            ext = ' target="_blank" rel="noopener"' if href.startswith("https://") else ""
            # Render inline formatting inside link label safely
            label_html = self._format_emphasis(html.escape(label_raw))
            for idx_m in re.finditer(r"\x00TOK(\d+)\x00", label_html):
                pass
            return stash(f'<a href="{html.escape(href)}"{ext}>{label_html}</a>')

        s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, s)

        # 6. Escape remaining raw HTML and apply bold/italic/strikethrough
        s = html.escape(s)
        s = self._format_emphasis(s)

        # 7. Restore stashed tokens (may be nested once, e.g., code inside link)
        for _ in range(3):
            if "\x00TOK" not in s:
                break
            s = re.sub(r"\x00TOK(\d+)\x00", lambda m: tokens[int(m.group(1))], s)
        return s

    @staticmethod
    def _format_emphasis(s: str) -> str:
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"<em>\1</em>", s)
        s = re.sub(r"~~(.+?)~~", r"<del>\1</del>", s)
        return s

    def render(self, md_text: str, strip_first_h1: bool = True) -> str:
        lines = md_text.splitlines()
        out: list[str] = []
        i = 0
        n = len(lines)
        skipped_h1 = False
        skipped_meta = False

        # Optionally strip top H1 and leading metadata bullet block on entry pages
        if strip_first_h1:
            while i < n and not lines[i].strip():
                i += 1
            if i < n and lines[i].startswith("# "):
                skipped_h1 = True
                i += 1
                while i < n and not lines[i].strip():
                    i += 1
                # Strip top metadata bullets (- **Date:**, - **Status:**, - **Verification Script:**)
                meta_start = i
                while i < n and re.match(
                    r"^-\s+\*\*(Date|Status|Verification Script|Peer Review|Hardening Commit|Scope):\*\*",
                    lines[i].strip(),
                ):
                    skipped_meta = True
                    i += 1
                if skipped_meta:
                    while i < n and (not lines[i].strip() or lines[i].strip() == "---"):
                        i += 1
                else:
                    i = meta_start

        while i < n:
            line = lines[i]
            s = line.strip()

            if not s:
                i += 1
                continue

            # Horizontal rule
            if re.match(r"^([-*_])\1{2,}$", s):
                out.append("<hr>")
                i += 1
                continue

            # Fenced code block
            m_fence = re.match(r"^```(\w*)", s)
            if m_fence:
                lang = html.escape(m_fence.group(1))
                i += 1
                code_lines: list[str] = []
                while i < n and not lines[i].strip().startswith("```"):
                    code_lines.append(lines[i])
                    i += 1
                i += 1  # consume closing fence
                cls = f' class="language-{lang}"' if lang else ""
                out.append(f"<pre><code{cls}>{html.escape(chr(10).join(code_lines))}</code></pre>")
                continue

            # Display math block $$...$$
            if s.startswith("$$"):
                if s.endswith("$$") and len(s) > 4:
                    math_body = s[2:-2].strip()
                    out.append(f'<div class="math-block">$$\n{html.escape(math_body)}\n$$</div>')
                    i += 1
                    continue
                math_lines = [s[2:]]
                i += 1
                while i < n and "$$" not in lines[i]:
                    math_lines.append(lines[i])
                    i += 1
                if i < n:
                    end_part = lines[i].split("$$", 1)[0]
                    math_lines.append(end_part)
                    i += 1
                math_body = "\n".join(math_lines).strip()
                out.append(f'<div class="math-block">$$\n{html.escape(math_body)}\n$$</div>')
                continue

            # Heading
            m_h = re.match(r"^(#{1,4})\s+(.*)$", s)
            if m_h:
                level = len(m_h.group(1))
                htext = m_h.group(2).strip()
                hid = self._unique_id(htext)
                if level in (2, 3):
                    self.toc.append((level, hid, htext))
                out.append(f'<h{level} id="{hid}">{self.render_inline(htext)}</h{level}>')
                i += 1
                continue

            # Standalone image line -> figure
            m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
            if m_img:
                alt = html.escape(m_img.group(1))
                src = html.escape(self._resolve_img(m_img.group(2)))
                out.append(
                    f'<figure class="md-figure"><a href="{src}" target="_blank" rel="noopener">'
                    f'<img src="{src}" alt="{alt}" loading="lazy"></a>'
                    + (f"<figcaption>{alt}</figcaption>" if alt else "")
                    + "</figure>"
                )
                i += 1
                continue

            # Blockquote
            if s.startswith(">"):
                bq_lines: list[str] = []
                while i < n and lines[i].strip().startswith(">"):
                    bq_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                    i += 1
                inner_html = self.render("\n".join(bq_lines), strip_first_h1=False)
                out.append(f"<blockquote>{inner_html}</blockquote>")
                continue

            # GFM Table
            if "|" in s and i + 1 < n and re.match(r"^\|?[\s:\-|]+\|[\s:\-|]*$", lines[i + 1].strip()):
                header_cells = self._split_table_row(s)
                align_cells = self._split_table_row(lines[i + 1].strip())
                aligns = []
                for ac in align_cells:
                    ac = ac.strip()
                    if ac.startswith(":") and ac.endswith(":"):
                        aligns.append("center")
                    elif ac.endswith(":"):
                        aligns.append("right")
                    else:
                        aligns.append("left")
                i += 2
                rows: list[list[str]] = []
                while i < n and "|" in lines[i] and lines[i].strip():
                    rows.append(self._split_table_row(lines[i].strip()))
                    i += 1
                t_html = ['<div class="table-wrap"><table><thead><tr>']
                for idx_c, cell in enumerate(header_cells):
                    al = aligns[idx_c] if idx_c < len(aligns) else "left"
                    t_html.append(f'<th style="text-align:{al}">{self.render_inline(cell)}</th>')
                t_html.append("</tr></thead><tbody>")
                for row in rows:
                    t_html.append("<tr>")
                    for idx_c, cell in enumerate(row):
                        al = aligns[idx_c] if idx_c < len(aligns) else "left"
                        t_html.append(f'<td style="text-align:{al}">{self.render_inline(cell)}</td>')
                    t_html.append("</tr>")
                t_html.append("</tbody></table></div>")
                out.append("".join(t_html))
                continue

            # Unordered or ordered list
            if re.match(r"^(\s*)([-*+]|\d+\.)\s+", line):
                list_html, i = self._parse_list(lines, i)
                out.append(list_html)
                continue

            # Paragraph
            para_lines = [s]
            i += 1
            while i < n:
                nxt = lines[i]
                ns = nxt.strip()
                if (
                    not ns
                    or ns.startswith(("#", ">", "```", "$$", "!["))
                    or re.match(r"^([-*_])\1{2,}$", ns)
                    or re.match(r"^(\s*)([-*+]|\d+\.)\s+", nxt)
                    or ("|" in ns and i + 1 < n and re.match(r"^\|?[\s:\-|]+\|[\s:\-|]*$", lines[i + 1].strip()))
                ):
                    break
                para_lines.append(ns)
                i += 1
            out.append(f"<p>{self.render_inline(' '.join(para_lines))}</p>")

        return "\n".join(out)

    @staticmethod
    def _split_table_row(row: str) -> list[str]:
        s = row.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|"):
            s = s[:-1]
        # Split on unescaped pipes outside inline code and inline math ($...$)
        cells: list[str] = []
        cur: list[str] = []
        in_code = False
        in_math = False
        idx = 0
        while idx < len(s):
            ch = s[idx]
            if ch == "`":
                in_code = not in_code
                cur.append(ch)
            elif ch == "$" and not in_code:
                in_math = not in_math
                cur.append(ch)
            elif ch == "\\" and idx + 1 < len(s) and s[idx + 1] == "|":
                cur.append("|")
                idx += 1
            elif ch == "|" and not in_code and not in_math:
                cells.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
            idx += 1
        cells.append("".join(cur).strip())
        return cells

    def _parse_list(self, lines: list[str], start: int) -> tuple[str, int]:
        m0 = re.match(r"^(\s*)([-*+]|\d+\.)\s+(.*)$", lines[start])
        assert m0 is not None
        base_indent = len(m0.group(1))
        is_ordered = m0.group(2)[0].isdigit()
        tag = "ol" if is_ordered else "ul"
        items: list[str] = []
        i = start
        n = len(lines)

        while i < n:
            m = re.match(r"^(\s*)([-*+]|\d+\.)\s+(.*)$", lines[i])
            if not m:
                break
            ind = len(m.group(1))
            if ind < base_indent:
                break
            if ind > base_indent:
                # Nested list attached to previous item
                sub_html, i = self._parse_list(lines, i)
                if items:
                    items[-1] = items[-1][:-5] + sub_html + "</li>"
                continue
            item_ordered = m.group(2)[0].isdigit()
            if item_ordered != is_ordered:
                break
            item_lines = [m.group(3).strip()]
            i += 1
            # Continuation lines indented past list marker
            while i < n and lines[i].strip():
                if re.match(r"^(\s*)([-*+]|\d+\.)\s+", lines[i]):
                    nxt_ind = len(re.match(r"^(\s*)", lines[i]).group(1))
                    if nxt_ind > base_indent:
                        sub_html, i = self._parse_list(lines, i)
                        item_lines.append("\x01SUB:" + sub_html)
                        continue
                    break
                if lines[i].startswith(" " * (base_indent + 2)) or lines[i].startswith("\t"):
                    item_lines.append(lines[i].strip())
                    i += 1
                else:
                    break
            # Build item HTML
            parts_html: list[str] = []
            text_buf: list[str] = []
            for il in item_lines:
                if il.startswith("\x01SUB:"):
                    if text_buf:
                        parts_html.append(self.render_inline(" ".join(text_buf)))
                        text_buf = []
                    parts_html.append(il[5:])
                else:
                    text_buf.append(il)
            if text_buf:
                parts_html.append(self.render_inline(" ".join(text_buf)))
            items.append(f"<li>{''.join(parts_html)}</li>")
            # Skip single blank line between list items if next is same list
            if i < n and not lines[i].strip() and i + 1 < n:
                m_nxt = re.match(r"^(\s*)([-*+]|\d+\.)\s+", lines[i + 1])
                if m_nxt and len(m_nxt.group(1)) == base_indent and (m_nxt.group(2)[0].isdigit() == is_ordered):
                    i += 1

        return f"<{tag}>{''.join(items)}</{tag}>", i


# ---------------------------------------------------------------------------
# Repository discovery (automatically picks up new categories & entries)
# ---------------------------------------------------------------------------

def parse_root_catalogue_table() -> dict[str, tuple[str, str, str | None, str | None]]:
    """Map 'topic/entries/file.md' -> (badge, audit_text, review_slug, commit_hash)."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    out: dict[str, tuple[str, str, str | None, str | None]] = {}
    for line in readme.splitlines():
        if not line.strip().startswith("|"):
            continue
        m_link = re.search(r"\(([^)]+/entries/[^)]+\.md)\)", line)
        if not m_link:
            continue
        rel_path = m_link.group(1).lstrip("./")
        cols = MarkdownRenderer._split_table_row(line)
        if len(cols) < 4:
            continue
        badge = cols[-2]
        audit_col = cols[-1]
        m_rev = re.search(r"reviews/(peer-review-[^)]+)\.md", audit_col)
        rev_slug = m_rev.group(1) if m_rev else None
        m_sha = re.search(r"`([0-9a-f]{7,12})`", audit_col)
        commit_hash = m_sha.group(1) if m_sha else None
        # Plain audit label (e.g., "Review #24")
        plain_audit = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", audit_col)
        plain_audit = re.sub(r"\s*\(`[0-9a-f]+`\)", "", plain_audit)
        plain_audit = plain_audit.replace("*", "").strip()
        out[rel_path] = (badge, plain_audit, rev_slug, commit_hash)
    return out


def discover_tracks_and_entries() -> tuple[list[TrackInfo], list[EntryInfo]]:
    cat_meta = parse_root_catalogue_table()
    # Preserve canonical order from README.md first, then alphabetical for any new tracks
    readme_txt = (ROOT / "README.md").read_text(encoding="utf-8")
    readme_order = re.findall(r"\(\./([a-z0-9_-]+)/\)", readme_txt)

    track_dirs = [
        p for p in ROOT.iterdir()
        if p.is_dir() and not p.name.startswith(".") and (p / "entries").is_dir() and (p / "README.md").exists()
    ]

    def track_sort(p: Path) -> tuple[int, str]:
        if p.name in readme_order:
            return (readme_order.index(p.name), p.name)
        return (999, p.name)

    track_dirs.sort(key=track_sort)

    tracks: list[TrackInfo] = []
    entries: list[EntryInfo] = []

    for tdir in track_dirs:
        slug = tdir.name
        t_readme = (tdir / "README.md").read_text(encoding="utf-8")
        full_name = next(
            (l[2:].strip() for l in t_readme.splitlines() if l.startswith("# ")),
            short_cat_name(slug),
        )
        # First prose paragraph of track README
        desc_lines: list[str] = []
        started = False
        for line in t_readme.splitlines():
            s = line.strip()
            if s.startswith("# "):
                started = True
                continue
            if not started:
                continue
            if not s:
                if desc_lines:
                    break
                continue
            if s.startswith((">", "#", "|", "-")):
                if desc_lines:
                    break
                continue
            desc_lines.append(s)
        desc = " ".join(desc_lines)
        t_info = TrackInfo(
            slug=slug,
            short_name=short_cat_name(slug),
            full_name=full_name,
            description=desc,
            has_synthesis=(tdir / "SYNTHESIS.md").exists(),
        )

        entry_files = sorted((tdir / "entries").glob("*.md"))
        for ef in entry_files:
            txt = ef.read_text(encoding="utf-8")
            raw_title = next(
                (l[2:].strip() for l in txt.splitlines() if l.startswith("# ")),
                ef.stem,
            )
            m_num = re.match(r"^(\d{3})", ef.stem)
            num = m_num.group(1) if m_num else "000"
            title = strip_md_prefix(raw_title)

            m_date = re.search(r"-\s+\*\*Date:\*\*\s*(.+)", txt)
            date_str = clean_date(m_date.group(1)) if m_date else ""

            m_vs = re.search(r"-\s+\*\*Verification Script:\*\*\s*(?:`([^`]+)`|\[[^\]]+\]\(([^)]+)\))", txt)
            script_rel = None
            if m_vs:
                raw_vs = m_vs.group(1) or m_vs.group(2)
                vs_abs = (ef.parent / raw_vs).resolve()
                if vs_abs.exists():
                    try:
                        script_rel = vs_abs.relative_to(ROOT).as_posix()
                    except ValueError:
                        script_rel = None

            rel_key = f"{slug}/entries/{ef.name}"
            badge, audit_text, rev_slug, commit_hash = cat_meta.get(rel_key, ("🟡", "", None, None))
            if not rev_slug:
                m_r = re.search(r"reviews/(peer-review-[a-z0-9-]+)\.md", txt)
                if m_r:
                    rev_slug = m_r.group(1)

            if "✅" in badge:
                status_tier = "full"
                status_label = f"Audited · {audit_text}" if audit_text else "Audited & hardened"
                t_info.audited_count += 1
            elif "🟡" in badge:
                status_tier = "partial"
                status_label = "Verified · pending audit"
            else:
                status_tier = "none"
                status_label = "Draft / exploratory"

            fig_count = len(re.findall(r"!\[[^\]]*\]\(([^)]+)\)", txt))
            summary_md = extract_summary(txt)

            t_info.entry_count += 1
            entries.append(
                EntryInfo(
                    track=slug,
                    track_short=t_info.short_name,
                    track_full=full_name,
                    stem=ef.stem,
                    num=num,
                    title=title,
                    date=date_str,
                    status_tier=status_tier,
                    status_label=status_label,
                    audit_text=audit_text,
                    review_slug=rev_slug,
                    commit_hash=commit_hash,
                    script_rel=script_rel,
                    summary_md=summary_md,
                    figure_count=fig_count,
                    md_path=ef.resolve(),
                    sort_key=(date_str, int(num) if num.isdigit() else 0, slug),
                )
            )
        tracks.append(t_info)

    return tracks, entries


# ---------------------------------------------------------------------------
# Design assets (CSS, JS, SVG brand mark)
# ---------------------------------------------------------------------------

FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" width="32" height="32" role="img" aria-label="Open Research Notebook">
  <rect width="32" height="32" rx="6" fill="#2c2030"/>
  <path d="M7.5 23V9.5h2.2l6.3 9.2 6.3-9.2h2.2V23h-2.1V13.1l-5.6 8.1h-1.6l-5.6-8.1V23H7.5z" fill="#fffbf6"/>
  <circle cx="25.2" cy="8.2" r="2.1" fill="#89b89e"/>
</svg>
"""

SITE_CSS = """/* Open Research Notebook (marcelolx/math) — Warm Editorial Catalogue */
:root {
  color-scheme: light;
  --paper: #fffbf6;
  --surface: #fffdf9;
  --ink: #422c41;
  --muted: #665364;
  --rule: #ded0d4;
  --rule-strong: #bca5b3;
  --control-line: #9b8493;
  --neutral-wash: #f2ebe4;
  --code-bg: #f5eee5;
  --accent: #7d3251;
  --accent-hover: #572038;
  --green: #285d49;
  --green-wash: #e7efe7;
  --violet: #665584;
  --violet-wash: #eee9f4;
  --focus: #7d3251;
  --serif: "Newsreader", Georgia, "Times New Roman", serif;
  --sans: "Geist", "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  --mono: ui-monospace, "SFMono-Regular", Consolas, "Liberation Mono", monospace;
  --max-width: 1180px;
  --page-gutter: clamp(20px, 5vw, 72px);
  font-family: var(--sans);
  color: var(--ink);
  background: var(--paper);
  line-height: 1.6;
  text-rendering: optimizeLegibility;
  -webkit-font-smoothing: antialiased;
}

*, *::before, *::after { box-sizing: border-box; }
html { scroll-behavior: smooth; scroll-padding-top: 32px; }
body { margin: 0; min-width: 280px; background: var(--paper); color: var(--ink); }
::selection { background: #e4cbd8; color: #422c41; }
:focus-visible { outline: 2px solid var(--focus); outline-offset: 4px; }
[hidden] { display: none !important; }
a { color: var(--accent); text-decoration-thickness: 1px; text-underline-offset: 0.2em; }
a:hover { color: var(--accent-hover); }
button, input, select { font: inherit; }
button, select { cursor: pointer; }
img, svg { max-width: 100%; }
h1, h2, h3, h4, p { margin-top: 0; }
h1, h2, h3 { text-wrap: balance; }
code, pre { font-family: var(--mono); }
main { min-height: 60vh; }

.container { width: min(var(--max-width), calc(100% - 2 * var(--page-gutter))); margin-inline: auto; }
.skip-link { position: fixed; z-index: 100; left: 20px; top: -100px; padding: 10px 18px; background: var(--ink); color: #fff; text-decoration: none; border-radius: 3px; }
.skip-link:focus { top: 12px; color: #fff; }

/* Header */
.site-header { border-bottom: 1px solid var(--rule); background: var(--surface); }
.header-inner { min-height: 82px; display: flex; align-items: center; justify-content: space-between; gap: 32px; }
.brand { display: inline-flex; align-items: center; gap: 11px; color: var(--ink); text-decoration: none; white-space: nowrap; font: 500 24px/1.1 var(--serif); letter-spacing: -0.025em; }
.brand:hover { color: var(--accent); }
.brand img { width: 28px; height: 28px; border-radius: 5px; }
.site-nav { display: flex; flex-wrap: wrap; align-items: center; column-gap: 26px; row-gap: 8px; font-size: 0.875rem; }
.site-nav a { text-decoration: none; color: var(--muted); padding-block: 8px; }
.site-nav a:hover, .site-nav a[aria-current="page"] { color: var(--accent); font-weight: 500; text-decoration: underline; text-underline-offset: 6px; }

/* Intro */
.intro { padding-block: clamp(42px, 5.5vw, 74px) 38px; }
.intro-title { max-width: 22ch; margin-bottom: 18px; font: 400 clamp(40px, 5.1vw, 70px)/1.03 var(--serif); letter-spacing: -0.033em; color: var(--ink); }
.intro-description { max-width: 72ch; margin-bottom: 16px; color: var(--muted); font-size: 1.0625rem; line-height: 1.65; }
.intro-meta { display: flex; flex-wrap: wrap; gap: 6px 10px; align-items: center; color: var(--muted); font-size: 0.84rem; font-variant-numeric: tabular-nums; margin-bottom: 0; }
.intro-meta .sep { color: var(--rule-strong); }

/* Filter bar */
.catalogue-tools { margin: 0; padding: 22px 0; border-block: 1px solid var(--rule-strong); }
.filter-fields { display: grid; grid-template-columns: minmax(220px, 1.35fr) minmax(180px, 240px) minmax(180px, 230px); gap: 20px; align-items: end; }
.filter-field label { display: block; margin-bottom: 7px; color: var(--muted); font-size: 0.875rem; font-weight: 500; }
.catalogue-tools input, .catalogue-tools select {
  display: block; width: 100%; min-width: 0; height: 45px;
  border: 1px solid var(--control-line); border-radius: 4px;
  background-color: var(--surface); color: var(--ink);
  padding: 9px 13px; font-size: 0.96rem;
  transition: border-color 150ms ease;
}
.catalogue-tools input:hover, .catalogue-tools select:hover,
.catalogue-tools input:focus, .catalogue-tools select:focus { border-color: var(--accent); }
.catalogue-tools input::placeholder { color: var(--muted); opacity: 0.8; }
.search-field { position: relative; }
.search-field input { padding-right: 40px; }
.search-key { position: absolute; right: 12px; bottom: 11px; padding: 1px 6px; border: 1px solid var(--rule); border-radius: 3px; color: var(--muted); font: 11px/1.6 var(--mono); pointer-events: none; background: var(--paper); }

.catalogue-summary { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px 20px; padding-block: 18px 14px; }
.summary-left { display: flex; align-items: baseline; gap: 16px; flex-wrap: wrap; }
#results-count { margin: 0; color: var(--muted); font-size: 0.84rem; font-variant-numeric: tabular-nums; }
.text-button { padding: 0; border: none; background: transparent; color: var(--accent); font-size: 0.84rem; text-decoration: underline; text-decoration-color: var(--rule-strong); text-underline-offset: 4px; }
.text-button:hover { color: var(--accent-hover); text-decoration-color: currentColor; }
.summary-right { display: flex; align-items: center; gap: 18px; flex-wrap: wrap; font-size: 0.84rem; }
.sort-inline { display: inline-flex; align-items: center; gap: 7px; color: var(--muted); }
.sort-inline select { height: auto; padding: 3px 8px; border: 1px solid var(--rule-strong); border-radius: 3px; background: var(--surface); color: var(--ink); font-size: 0.82rem; }
.summary-right a { text-decoration-color: var(--rule-strong); }

/* Result rows */
.result-list { margin: 0; padding: 0; }
.result-row {
  position: relative;
  display: grid;
  grid-template-columns: minmax(0, 1fr) 14.5rem;
  gap: 28px;
  padding: 26px 0 28px;
  border-bottom: 1px solid var(--rule);
  transition: border-color 180ms ease;
}
.result-row:first-child { border-top: 1px solid var(--rule); }
.result-row:hover { border-bottom-color: var(--rule-strong); }
.result-main { min-width: 0; }
.result-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 12px; margin: 0 0 7px; color: var(--muted); font-size: 0.8125rem; font-variant-numeric: tabular-nums; }
.result-meta .meta-sep { color: var(--rule-strong); }
.result-title { margin: 0 0 9px; font: 450 clamp(22px, 2vw, 26px)/1.22 var(--serif); letter-spacing: -0.016em; text-wrap: pretty; }
.result-title a { color: var(--ink); text-decoration: none; }
.result-title a:hover { color: var(--accent); text-decoration: underline; text-decoration-color: var(--rule-strong); text-decoration-thickness: 1px; text-underline-offset: 4px; }
.result-summary { max-width: 78ch; margin: 0; color: var(--muted); font-size: 0.98rem; line-height: 1.68; text-wrap: pretty; }
.result-summary code { padding: 0 3px; background: var(--neutral-wash); color: #594252; font-size: 0.88em; border-radius: 2px; }
.result-summary strong { font-weight: 500; color: var(--ink); }

.result-side { display: flex; flex-direction: column; align-items: flex-start; gap: 12px; padding-top: 4px; }
.result-links { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px; font-size: 0.86rem; }
.result-links a { text-decoration-color: var(--rule-strong); }
.result-links a:hover { text-decoration-color: currentColor; }

/* Status pills */
.status { display: inline-flex; align-items: center; width: fit-content; gap: 7px; padding: 4px 10px; border-radius: 3px; background: var(--neutral-wash); color: #595256; font: 450 0.8125rem/1.45 var(--sans); }
.status::before { content: ""; flex: 0 0 auto; width: 6px; height: 6px; border: 1px solid currentColor; border-radius: 50%; }
.status[data-status="full"] { background: var(--green-wash); color: var(--green); }
.status[data-status="full"]::before { background: currentColor; }
.status[data-status="partial"] { background: var(--violet-wash); color: var(--violet); }
.status[data-status="partial"]::before { background: currentColor; }
.status[data-status="none"] { background: var(--neutral-wash); color: #595256; }

.empty-state { padding: 52px 0 64px; border-block: 1px solid var(--rule); }
.empty-state h2 { font: 400 30px/1.2 var(--serif); margin-bottom: 10px; }
.empty-state p { max-width: 60ch; color: var(--muted); font-size: 0.92rem; }

/* Track cards (Syntheses index) */
.track-list { margin: 0; padding: 0; }
.track-row { display: grid; grid-template-columns: minmax(0, 1fr) 14.5rem; gap: 28px; padding: 28px 0; border-bottom: 1px solid var(--rule); }
.track-row:first-child { border-top: 1px solid var(--rule); }

/* Detail / Article layout */
.breadcrumbs { margin: 28px 0 0; color: var(--muted); font-size: 0.82rem; display: flex; flex-wrap: wrap; gap: 7px; align-items: center; }
.breadcrumbs a { color: var(--muted); text-decoration-color: var(--rule-strong); }
.breadcrumbs a:hover { color: var(--accent); }
.article-header { padding-block: 22px 32px; border-bottom: 1px solid var(--rule); }
.article-header h1 { max-width: 38ch; margin-bottom: 16px; font: 400 clamp(28px, 3.1vw, 44px)/1.14 var(--serif); letter-spacing: -0.024em; color: var(--ink); }
.article-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 18px; margin: 0; font: 0.86rem/1.6 var(--sans); color: var(--muted); }
.article-meta a { text-decoration-color: var(--rule-strong); }

.article-layout { display: grid; grid-template-columns: 224px minmax(0, 1fr); gap: clamp(32px, 4.5vw, 64px); align-items: start; padding-block: 32px 68px; }
.article-sidebar { position: sticky; top: 26px; min-width: 0; max-height: calc(100vh - 52px); overflow: auto; scrollbar-width: thin; scrollbar-color: var(--rule-strong) transparent; }
.article-sidebar h2 { margin: 0 0 11px; font-family: var(--sans); font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
.sidebar-section { margin-bottom: 26px; }
.article-sidebar ul { margin: 0; padding: 0; list-style: none; }
.article-sidebar li { margin-bottom: 6px; }
.article-sidebar a { display: inline-block; max-width: 100%; color: var(--muted); font-size: 0.85rem; line-height: 1.55; text-decoration: none; overflow-wrap: anywhere; }
.article-sidebar a:hover { color: var(--accent); text-decoration: underline; text-underline-offset: 4px; }
.page-toc { padding-top: 20px; border-top: 1px solid var(--rule); }
.page-toc li.toc-3 { padding-left: 12px; font-size: 0.81rem; }

.article-body { min-width: 0; }
@media (min-width: 781px) {
  .article-layout > .article-body {
    border-left: 1px solid var(--rule);
    padding: 24px clamp(26px, 3.2vw, 46px);
    background: var(--surface);
  }
  .article-sidebar { padding-top: 8px; }
}

.prose { min-width: 0; max-width: 78ch; color: var(--ink); font-family: var(--serif); font-size: 1.15rem; font-weight: 400; line-height: 1.72; overflow-wrap: break-word; }
.prose > :first-child { margin-top: 0; }
.prose p { margin-bottom: 1.15em; }
.prose h1, .prose h2, .prose h3, .prose h4 { color: var(--ink); scroll-margin-top: 26px; font-family: var(--serif); font-weight: 500; line-height: 1.25; letter-spacing: -0.015em; text-wrap: pretty; }
.prose h2 { font-size: 1.55em; margin-block: 1.7em 0.6em; padding-bottom: 0.25em; border-bottom: 1px solid var(--rule); }
.prose h3 { font-size: 1.22em; margin-block: 1.45em 0.5em; }
.prose h4 { font-size: 1.05em; margin-block: 1.25em 0.45em; }
.prose ul, .prose ol { margin-block: 0 1.25em; padding-left: 1.45em; }
.prose li { margin-block: 0.32em; }
.prose strong { font-weight: 600; }
.prose a { text-decoration-color: var(--rule-strong); overflow-wrap: anywhere; }
.prose a:hover { text-decoration-color: currentColor; }
.prose code { border-radius: 3px; padding: 0.12em 0.28em; background: var(--neutral-wash); color: #594252; font-size: 0.82em; overflow-wrap: anywhere; }
.prose pre { max-width: 100%; overflow-x: auto; padding: 18px 20px; border: 1px solid var(--rule); border-radius: 4px; background: var(--code-bg); font-size: 0.85rem; line-height: 1.65; }
.prose pre code { padding: 0; background: none; font-size: inherit; overflow-wrap: normal; }
.prose blockquote { margin: 1.4em 0; border-left: 2px solid var(--rule-strong); padding: 0.3em 0 0.3em 1.2em; color: var(--muted); }
.prose blockquote > :last-child { margin-bottom: 0; }
.prose hr { margin-block: 2.2em; border: 0; border-top: 1px solid var(--rule); }

.table-wrap { max-width: 100%; overflow-x: auto; margin-block: 1.4em; scrollbar-width: thin; scrollbar-color: var(--rule-strong) transparent; }
.prose table { width: 100%; border-collapse: collapse; font-family: var(--sans); font-size: 0.84rem; line-height: 1.55; }
.prose th, .prose td { text-align: left; vertical-align: top; padding: 10px 13px; border-bottom: 1px solid var(--rule); }
.prose th { background: #eee5eb; color: var(--ink); font-weight: 550; white-space: nowrap; }
.prose tr:hover td { background: #faf5f0; }

.md-figure { margin: 1.6em 0; padding: 12px; background: #fff; border: 1px solid var(--rule); border-radius: 4px; }
.md-figure a { display: block; }
.md-figure img { display: block; width: 100%; height: auto; border-radius: 2px; }
.md-figure figcaption { margin-top: 10px; color: var(--muted); font: 0.82rem/1.55 var(--sans); }

.math-block { max-width: 100%; overflow-x: auto; padding-block: 0.35em; margin-block: 1.15em; }

/* Footer */
.site-footer { margin-top: 52px; padding-block: 28px 38px; border-top: 1px solid var(--rule-strong); background: var(--surface); color: var(--muted); font-size: 0.82rem; }
.footer-inner { display: flex; align-items: flex-start; justify-content: space-between; gap: 18px 36px; flex-wrap: wrap; }
.site-footer p { margin-bottom: 4px; max-width: 78ch; }
.site-footer a { color: var(--muted); text-decoration-color: var(--rule-strong); }
.site-footer a:hover { color: var(--accent); text-decoration-color: currentColor; }
.footer-links { display: flex; flex-wrap: wrap; gap: 10px 20px; }

/* Responsive */
@media (max-width: 980px) {
  .filter-fields { grid-template-columns: minmax(200px, 1.15fr) minmax(150px, 0.9fr) minmax(150px, 0.9fr); gap: 14px; }
  .result-row, .track-row { grid-template-columns: minmax(0, 1fr) 12.5rem; gap: 22px; }
  .article-layout { grid-template-columns: 185px minmax(0, 1fr); gap: 28px; }
}
@media (max-width: 780px) {
  :root { --page-gutter: 22px; }
  .header-inner { min-height: 70px; gap: 14px; flex-wrap: wrap; padding-block: 14px; }
  .filter-fields { grid-template-columns: 1fr 1fr; gap: 12px; }
  .search-field { grid-column: 1 / -1; }
  .search-key { display: none; }
  .result-row, .track-row { grid-template-columns: minmax(0, 1fr); gap: 14px; padding-block: 22px; }
  .result-side { flex-direction: row; flex-wrap: wrap; align-items: center; gap: 10px 18px; }
  .article-layout { grid-template-columns: minmax(0, 1fr); gap: 24px; padding-top: 22px; }
  .article-sidebar { position: static; max-height: none; border-bottom: 1px solid var(--rule); padding-bottom: 18px; }
  .prose { font-size: 1.08rem; }
}
@media (max-width: 480px) {
  .filter-fields { grid-template-columns: 1fr; }
}
"""

SITE_JS = """/* Live catalogue search, dynamic category & status filtering, sort, and URL sync */
(function () {
  const list = document.getElementById("result-list");
  if (!list) return;

  const searchInput = document.getElementById("filter-search");
  const categorySelect = document.getElementById("filter-category");
  const statusSelect = document.getElementById("filter-status");
  const sortSelect = document.getElementById("filter-sort");
  const countEl = document.getElementById("results-count");
  const clearBtn = document.getElementById("clear-filters");
  const emptyEl = document.getElementById("empty-state");
  const emptyReset = document.getElementById("empty-reset");
  const rows = Array.from(list.querySelectorAll(".result-row"));

  // Hydrate initial state from URL parameters
  const params = new URLSearchParams(window.location.search);
  if (params.has("q") && searchInput) searchInput.value = params.get("q");
  if (params.has("category") && categorySelect) {
    const c = params.get("category");
    if ([...categorySelect.options].some((o) => o.value === c)) categorySelect.value = c;
  }
  if (params.has("status") && statusSelect) {
    const st = params.get("status");
    if ([...statusSelect.options].some((o) => o.value === st)) statusSelect.value = st;
  }
  if (params.has("sort") && sortSelect) {
    const so = params.get("sort");
    if ([...sortSelect.options].some((o) => o.value === so)) sortSelect.value = so;
  }

  function applySort() {
    if (!sortSelect) return;
    const mode = sortSelect.value;
    const sorted = rows.slice().sort((a, b) => {
      if (mode === "oldest") {
        return (a.dataset.date || "").localeCompare(b.dataset.date || "") ||
               Number(a.dataset.num || 0) - Number(b.dataset.num || 0);
      }
      if (mode === "category") {
        return (a.dataset.categoryOrder || "99").localeCompare(b.dataset.categoryOrder || "99") ||
               Number(a.dataset.num || 0) - Number(b.dataset.num || 0);
      }
      // Default: newest first (date desc, then entry num desc)
      return (b.dataset.date || "").localeCompare(a.dataset.date || "") ||
             Number(b.dataset.num || 0) - Number(a.dataset.num || 0);
    });
    const frag = document.createDocumentFragment();
    sorted.forEach((r) => frag.appendChild(r));
    list.appendChild(frag);
  }

  function updateUrl(q, cat, st, sort) {
    const u = new URL(window.location.href);
    if (q) u.searchParams.set("q", q); else u.searchParams.delete("q");
    if (cat && cat !== "all") u.searchParams.set("category", cat); else u.searchParams.delete("category");
    if (st && st !== "all") u.searchParams.set("status", st); else u.searchParams.delete("status");
    if (sort && sort !== "newest") u.searchParams.set("sort", sort); else u.searchParams.delete("sort");
    window.history.replaceState(null, "", u.pathname + u.search + u.hash);
  }

  function applyFilters() {
    const q = (searchInput ? searchInput.value : "").trim().toLowerCase();
    const terms = q ? q.split(/\\s+/).filter(Boolean) : [];
    const cat = categorySelect ? categorySelect.value : "all";
    const st = statusSelect ? statusSelect.value : "all";
    const sort = sortSelect ? sortSelect.value : "newest";

    let visible = 0;
    for (const row of rows) {
      const rCat = row.dataset.category || "";
      const rSt = row.dataset.status || "";
      const hay = row.dataset.search || "";
      const okCat = cat === "all" || rCat === cat;
      const okSt = st === "all" || rSt === st;
      const okQ = terms.length === 0 || terms.every((t) => hay.includes(t));
      const show = okCat && okSt && okQ;
      row.hidden = !show;
      if (show) visible++;
    }

    const total = rows.length;
    const isFiltered = Boolean(q || cat !== "all" || st !== "all");
    if (countEl) {
      countEl.textContent = isFiltered
        ? `${visible} of ${total} ${total === 1 ? "entry" : "entries"}`
        : `${total} ${total === 1 ? "entry" : "entries"}`;
    }
    if (clearBtn) clearBtn.hidden = !isFiltered;
    if (emptyEl) emptyEl.hidden = visible > 0;
    updateUrl(q, cat, st, sort);
  }

  function resetFilters() {
    if (searchInput) searchInput.value = "";
    if (categorySelect) categorySelect.value = "all";
    if (statusSelect) statusSelect.value = "all";
    applyFilters();
    if (searchInput) searchInput.focus();
  }

  if (searchInput) searchInput.addEventListener("input", applyFilters);
  if (categorySelect) categorySelect.addEventListener("change", applyFilters);
  if (statusSelect) statusSelect.addEventListener("change", applyFilters);
  if (sortSelect) sortSelect.addEventListener("change", () => { applySort(); applyFilters(); });
  if (clearBtn) clearBtn.addEventListener("click", resetFilters);
  if (emptyReset) emptyReset.addEventListener("click", resetFilters);

  // Keyboard shortcut: '/' focuses search, 'Escape' clears when focused
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && !e.metaKey && !e.ctrlKey && !e.altKey) {
      const tag = (document.activeElement && document.activeElement.tagName) || "";
      if (!["INPUT", "TEXTAREA", "SELECT"].includes(tag) && searchInput) {
        e.preventDefault();
        searchInput.focus();
      }
    } else if (e.key === "Escape" && document.activeElement === searchInput && searchInput.value) {
      searchInput.value = "";
      applyFilters();
    }
  });

  applySort();
  applyFilters();
})();
"""


# ---------------------------------------------------------------------------
# HTML layout shells
# ---------------------------------------------------------------------------

def render_head(title: str, description: str, prefix: str, include_katex: bool = True) -> str:
    katex = ""
    if include_katex:
        katex = (
            '\n<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous">'
            '\n<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>'
            '\n<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous"'
            " onload=\"renderMathInElement(document.body,{delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}],throwOnError:false});\"></script>"
        )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<meta name="theme-color" content="#fffbf6">
<title>{html.escape(title)}</title>
<meta name="description" content="{html.escape(description)}">
<link rel="icon" type="image/svg+xml" href="{prefix}assets/favicon.svg">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&display=swap" rel="stylesheet">
<link rel="stylesheet" href="{prefix}assets/site.css">{katex}
</head>"""


def render_header(prefix: str, active_nav: str) -> str:
    def nav_link(href: str, label: str, key: str, external: bool = False) -> str:
        cur = ' aria-current="page"' if active_nav == key else ""
        ext = ' target="_blank" rel="noopener"' if external else ""
        return f'<a href="{href}"{cur}{ext}>{label}</a>'

    return f"""<a class="skip-link" href="#main">Skip to content</a>
<header class="site-header">
  <div class="container header-inner">
    <a class="brand" href="{prefix}">
      <img src="{prefix}assets/favicon.svg" alt="" width="28" height="28">
      <span>{SITE_TITLE}</span>
    </a>
    <nav class="site-nav" aria-label="Main navigation">
      {nav_link(prefix or "./", "Entries", "entries")}
      {nav_link(f"{prefix}syntheses/", "Syntheses", "syntheses")}
      {nav_link(f"{prefix}reviews/", "Peer reviews", "reviews")}
      {nav_link(f"{prefix}methodology/", "Methodology", "methodology")}
      {nav_link(REPO_URL, "GitHub", "github", external=True)}
    </nav>
  </div>
</header>"""


def render_footer(prefix: str, git_sha: str, source_rel: str | None = None) -> str:
    src_link = (
        f'<a href="{REPO_URL}/blob/main/{source_rel}" target="_blank" rel="noopener">View source</a>'
        if source_rel
        else f'<a href="{REPO_URL}" target="_blank" rel="noopener">Repository</a>'
    )
    return f"""<footer class="site-footer">
  <div class="container footer-inner">
    <p><strong>marcelolx/math</strong> — Open-notebook computational physics &amp; engineering research. Code under MIT; notes &amp; figures under CC BY 4.0.</p>
    <nav class="footer-links" aria-label="Footer navigation">
      {src_link}
      <a href="{prefix}syntheses/">Syntheses</a>
      <a href="{prefix}reviews/">Peer reviews</a>
      <a href="{prefix}methodology/">Methodology</a>
      <a href="{REPO_URL}/commit/{git_sha}" target="_blank" rel="noopener">Build {git_sha}</a>
    </nav>
  </div>
</footer>"""


# ---------------------------------------------------------------------------
# Site builder
# ---------------------------------------------------------------------------

def build_site(out_dir: Path) -> dict[str, int]:
    git_sha = get_git_short_sha()
    tracks, entries = discover_tracks_and_entries()

    # Count total peer reviews from reviews/README.md ledger rows
    rev_readme = (ROOT / "reviews" / "README.md").read_text(encoding="utf-8")
    ledger_nums = [
        int(m.group(1))
        for m in re.finditer(r"^\|\s*\*\*(\d+)\*\*\s*\|", rev_readme, flags=re.MULTILINE)
    ]
    total_reviews = max(ledger_nums) if ledger_nums else 0
    review_files = sorted((ROOT / "reviews").glob("peer-review-*.md"))

    # Build lookup maps for internal markdown link rewriting
    known_entries: dict[Path, str] = {}
    for e in entries:
        known_entries[e.md_path] = f"entries/{e.track}/{e.stem}/"

    known_reviews: dict[Path, str] = {}
    for rf in review_files:
        known_reviews[rf.resolve()] = f"reviews/{rf.stem}/"

    known_syntheses: dict[Path, str] = {}
    for t in tracks:
        sp = (ROOT / t.slug / "SYNTHESIS.md").resolve()
        if sp.exists():
            known_syntheses[sp] = f"syntheses/{t.slug}/"

    # Prepare output directory cleanly (wipe generated HTML & old flat PNGs, keep .nojekyll)
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("entries", "syntheses", "reviews", "methodology", "assets"):
        target = out_dir / sub
        if target.exists():
            shutil.rmtree(target)
    (out_dir / "assets").mkdir(parents=True, exist_ok=True)
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    (out_dir / "assets" / "favicon.svg").write_text(FAVICON_SVG, encoding="utf-8")
    (out_dir / "assets" / "site.css").write_text(SITE_CSS, encoding="utf-8")
    (out_dir / "assets" / "site.js").write_text(SITE_JS, encoding="utf-8")

    # Helper to render inline markdown for catalogue titles/summaries
    dummy_renderer = MarkdownRenderer(
        ROOT / "README.md", 0, out_dir, known_entries, known_reviews, known_syntheses
    )

    # 1. Build all Entry detail pages (docs/entries/<track>/<stem>/index.html)
    track_entries_map: dict[str, list[EntryInfo]] = {t.slug: [] for t in tracks}
    for e in entries:
        track_entries_map[e.track].append(e)

    for e in entries:
        siblings = track_entries_map[e.track]
        idx = siblings.index(e)
        prev_e = siblings[idx - 1] if idx > 0 else None
        next_e = siblings[idx + 1] if idx + 1 < len(siblings) else None

        md_txt = e.md_path.read_text(encoding="utf-8")
        renderer = MarkdownRenderer(
            e.md_path, 3, out_dir, known_entries, known_reviews, known_syntheses
        )
        body_html = renderer.render(md_txt, strip_first_h1=True)

        # Sidebar links & TOC
        meta_items = []
        if e.review_slug:
            meta_items.append(
                f'<li><a href="../../../reviews/{e.review_slug}/">Read {html.escape(e.audit_text or "peer review")}</a></li>'
            )
        elif e.audit_text:
            meta_items.append(
                f'<li><a href="../../../reviews/">Peer review ledger ({html.escape(e.audit_text)})</a></li>'
            )
        if e.commit_hash:
            meta_items.append(
                f'<li><a href="{REPO_URL}/commit/{e.commit_hash}" target="_blank" rel="noopener">Hardening commit <code>{e.commit_hash}</code></a></li>'
            )
        if e.script_rel:
            meta_items.append(
                f'<li><a href="{REPO_URL}/blob/main/{e.script_rel}" target="_blank" rel="noopener">Verification script</a></li>'
            )
        meta_items.append(
            f'<li><a href="../../../syntheses/{e.track}/">{html.escape(e.track_short)} synthesis</a></li>'
        )
        meta_items.append(
            f'<li><a href="{REPO_URL}/blob/main/{e.track}/entries/{e.stem}.md" target="_blank" rel="noopener">Markdown source</a></li>'
        )

        nav_items = []
        if prev_e:
            nav_items.append(
                f'<li><a href="../../../entries/{prev_e.track}/{prev_e.stem}/">&larr; Entry {prev_e.num}</a></li>'
            )
        if next_e:
            nav_items.append(
                f'<li><a href="../../../entries/{next_e.track}/{next_e.stem}/">Entry {next_e.num} &rarr;</a></li>'
            )
        nav_items.append(
            f'<li><a href="../../../?category={e.track}">All {html.escape(e.track_short.lower())} entries</a></li>'
        )

        toc_html = ""
        if renderer.toc:
            toc_lis = "".join(
                f'<li class="toc-{lvl}"><a href="#{hid}">{dummy_renderer.render_inline(ht)}</a></li>'
                for lvl, hid, ht in renderer.toc
            )
            toc_html = f'<nav class="sidebar-section page-toc" aria-label="On this page"><h2>On this page</h2><ul>{toc_lis}</ul></nav>'

        title_html = dummy_renderer.render_inline(e.title)
        plain_title = re.sub(r"<[^>]+>", "", title_html)
        page_html = (
            render_head(f"Entry {e.num}: {plain_title} | {SITE_TITLE}", e.summary_md[:180], "../../../")
            + f'\n<body class="detail-page">\n'
            + render_header("../../../", "entries")
            + f"""
<main id="main" class="container">
  <nav class="breadcrumbs" aria-label="Breadcrumb">
    <a href="../../../">All entries</a>
    <span aria-hidden="true">/</span>
    <a href="../../../?category={e.track}">{html.escape(e.track_short)}</a>
    <span aria-hidden="true">/</span>
    <span>Entry {e.num}</span>
  </nav>
  <header class="article-header">
    <h1>{title_html}</h1>
    <p class="article-meta">
      <span class="status" data-status="{e.status_tier}">{html.escape(e.status_label)}</span>
      <span>{html.escape(e.track_full)} · Entry {e.num}</span>
      {f'<span>{html.escape(e.date)}</span>' if e.date else ''}
    </p>
  </header>
  <div class="article-layout">
    <aside class="article-sidebar">
      <section class="sidebar-section">
        <h2>Verification &amp; links</h2>
        <ul>{''.join(meta_items)}</ul>
      </section>
      <nav class="sidebar-section" aria-label="Track navigation">
        <h2>Track navigation</h2>
        <ul>{''.join(nav_items)}</ul>
      </nav>
      {toc_html}
    </aside>
    <article class="article-body prose">
      {body_html}
    </article>
  </div>
</main>
"""
            + render_footer("../../../", git_sha, f"{e.track}/entries/{e.stem}.md")
            + "\n</body>\n</html>\n"
        )
        ep_dir = out_dir / "entries" / e.track / e.stem
        ep_dir.mkdir(parents=True, exist_ok=True)
        (ep_dir / "index.html").write_text(page_html, encoding="utf-8")

    # 2. Build Syntheses index & per-track synthesis pages
    track_rows_html: list[str] = []
    for t in tracks:
        status_tier = "full" if t.audited_count == t.entry_count and t.entry_count > 0 else "partial"
        status_lbl = (
            f"{t.audited_count}/{t.entry_count} entries audited"
            if t.entry_count
            else "No entries yet"
        )
        track_rows_html.append(f"""<article class="track-row">
  <div class="result-main">
    <div class="result-meta"><span>{html.escape(t.short_name)}</span><span class="meta-sep">·</span><span>{t.entry_count} {'entry' if t.entry_count == 1 else 'entries'}</span></div>
    <h2 class="result-title"><a href="{t.slug}/">{html.escape(t.full_name)}</a></h2>
    <p class="result-summary">{dummy_renderer.render_inline(t.description)}</p>
  </div>
  <div class="result-side">
    <span class="status" data-status="{status_tier}">{html.escape(status_lbl)}</span>
    <div class="result-links">
      <a href="{t.slug}/">Read synthesis</a>
      <a href="../?category={t.slug}">Filter entries</a>
    </div>
  </div>
</article>""")

        synth_path = (ROOT / t.slug / "SYNTHESIS.md").resolve()
        if synth_path.exists():
            s_renderer = MarkdownRenderer(
                synth_path, 2, out_dir, known_entries, known_reviews, known_syntheses
            )
            s_body = s_renderer.render(synth_path.read_text(encoding="utf-8"), strip_first_h1=True)
            s_toc_lis = "".join(
                f'<li class="toc-{lvl}"><a href="#{hid}">{dummy_renderer.render_inline(ht)}</a></li>'
                for lvl, hid, ht in s_renderer.toc
            )
            s_toc = f'<nav class="sidebar-section page-toc" aria-label="On this page"><h2>On this page</h2><ul>{s_toc_lis}</ul></nav>' if s_toc_lis else ""
            s_html = (
                render_head(f"{t.full_name} — Synthesis | {SITE_TITLE}", t.description[:180], "../../")
                + '\n<body class="detail-page">\n'
                + render_header("../../", "syntheses")
                + f"""
<main id="main" class="container">
  <nav class="breadcrumbs" aria-label="Breadcrumb">
    <a href="../../">All entries</a>
    <span aria-hidden="true">/</span>
    <a href="../">Syntheses</a>
    <span aria-hidden="true">/</span>
    <span>{html.escape(t.short_name)}</span>
  </nav>
  <header class="article-header">
    <h1>{html.escape(t.full_name)} — Synthesis</h1>
    <p class="article-meta">
      <span class="status" data-status="{status_tier}">{html.escape(status_lbl)}</span>
      <span>Consolidated design laws, documented dead ends &amp; open problems</span>
    </p>
  </header>
  <div class="article-layout">
    <aside class="article-sidebar">
      <section class="sidebar-section">
        <h2>Track links</h2>
        <ul>
          <li><a href="../../?category={t.slug}">Browse all {t.entry_count} entries</a></li>
          <li><a href="../">All syntheses</a></li>
          <li><a href="{REPO_URL}/blob/main/{t.slug}/SYNTHESIS.md" target="_blank" rel="noopener">Markdown source</a></li>
        </ul>
      </section>
      {s_toc}
    </aside>
    <article class="article-body prose">
      {s_body}
    </article>
  </div>
</main>
"""
                + render_footer("../../", git_sha, f"{t.slug}/SYNTHESIS.md")
                + "\n</body>\n</html>\n"
            )
            sp_dir = out_dir / "syntheses" / t.slug
            sp_dir.mkdir(parents=True, exist_ok=True)
            (sp_dir / "index.html").write_text(s_html, encoding="utf-8")

    synth_index_html = (
        render_head(f"Track Syntheses | {SITE_TITLE}", "Consolidated design laws, dead ends, and verified scope across research tracks.", "../")
        + '\n<body>\n'
        + render_header("../", "syntheses")
        + f"""
<main id="main" class="container">
  <section class="intro">
    <h1 class="intro-title">Track syntheses</h1>
    <p class="intro-description">Consolidated design laws, peer-review retractions, documented dead ends, and open problems distilled across each research category.</p>
    <p class="intro-meta"><span>{len(tracks)} research categories</span><span class="sep">·</span><span>{len(entries)} total entries</span><span class="sep">·</span><span>{total_reviews} peer reviews</span></p>
  </section>
  <section class="track-list" aria-label="Research tracks">
    {''.join(track_rows_html)}
  </section>
</main>
"""
        + render_footer("../", git_sha)
        + "\n</body>\n</html>\n"
    )
    (out_dir / "syntheses").mkdir(parents=True, exist_ok=True)
    (out_dir / "syntheses" / "index.html").write_text(synth_index_html, encoding="utf-8")

    # 3. Build Peer Reviews Ledger & individual archived review pages
    rev_renderer = MarkdownRenderer(
        ROOT / "reviews" / "README.md", 1, out_dir, known_entries, known_reviews, known_syntheses
    )
    rev_body = rev_renderer.render(rev_readme, strip_first_h1=True)
    rev_index_html = (
        render_head(f"Peer Reviews | {SITE_TITLE}", "Independent cross-model adversarial peer review ledger and full archived receipts.", "../")
        + '\n<body>\n'
        + render_header("../", "reviews")
        + f"""
<main id="main" class="container">
  <section class="intro">
    <h1 class="intro-title">Peer reviews</h1>
    <p class="intro-description">Every headline research entry undergoes an independent, read-only adversarial cross-model audit. All Critical and Moderate findings are hardened before an entry is marked audited.</p>
    <p class="intro-meta"><span>{total_reviews} completed cross-model peer reviews</span><span class="sep">·</span><span>{len(review_files)} full archived receipts</span></p>
  </section>
  <article class="prose" style="max-width: 100%;">
    {rev_body}
  </article>
</main>
"""
        + render_footer("../", git_sha, "reviews/README.md")
        + "\n</body>\n</html>\n"
    )
    (out_dir / "reviews").mkdir(parents=True, exist_ok=True)
    (out_dir / "reviews" / "index.html").write_text(rev_index_html, encoding="utf-8")

    for rf in review_files:
        rf_txt = rf.read_text(encoding="utf-8")
        rf_title = next((l[2:].strip() for l in rf_txt.splitlines() if l.startswith("# ")), rf.stem)
        rf_renderer = MarkdownRenderer(
            rf.resolve(), 2, out_dir, known_entries, known_reviews, known_syntheses
        )
        rf_body = rf_renderer.render(rf_txt, strip_first_h1=True)
        rf_toc_lis = "".join(
            f'<li class="toc-{lvl}"><a href="#{hid}">{dummy_renderer.render_inline(ht)}</a></li>'
            for lvl, hid, ht in rf_renderer.toc
        )
        rf_toc = f'<nav class="sidebar-section page-toc" aria-label="On this page"><h2>On this page</h2><ul>{rf_toc_lis}</ul></nav>' if rf_toc_lis else ""
        rf_html = (
            render_head(f"{rf_title} | {SITE_TITLE}", f"Archived independent adversarial peer review receipt: {rf_title}.", "../../")
            + '\n<body class="detail-page">\n'
            + render_header("../../", "reviews")
            + f"""
<main id="main" class="container">
  <nav class="breadcrumbs" aria-label="Breadcrumb">
    <a href="../../">All entries</a>
    <span aria-hidden="true">/</span>
    <a href="../">Peer reviews</a>
    <span aria-hidden="true">/</span>
    <span>{html.escape(rf.stem)}</span>
  </nav>
  <header class="article-header">
    <h1>{dummy_renderer.render_inline(rf_title)}</h1>
    <p class="article-meta">
      <span class="status" data-status="full">Archived read-only audit receipt</span>
      <a href="{REPO_URL}/blob/main/reviews/{rf.name}" target="_blank" rel="noopener">Raw Markdown</a>
    </p>
  </header>
  <div class="article-layout">
    <aside class="article-sidebar">
      <section class="sidebar-section">
        <h2>Audit links</h2>
        <ul>
          <li><a href="../">All peer reviews</a></li>
          <li><a href="{REPO_URL}/blob/main/reviews/{rf.name}" target="_blank" rel="noopener">Markdown source</a></li>
        </ul>
      </section>
      {rf_toc}
    </aside>
    <article class="article-body prose">
      {rf_body}
    </article>
  </div>
</main>
"""
            + render_footer("../../", git_sha, f"reviews/{rf.name}")
            + "\n</body>\n</html>\n"
        )
        rf_dir = out_dir / "reviews" / rf.stem
        rf_dir.mkdir(parents=True, exist_ok=True)
        (rf_dir / "index.html").write_text(rf_html, encoding="utf-8")

    # 4. Build Methodology page (AGENTS.md + HISTORY.md)
    agents_txt = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    history_txt = (ROOT / "HISTORY.md").read_text(encoding="utf-8")
    m_renderer = MarkdownRenderer(
        ROOT / "AGENTS.md", 1, out_dir, known_entries, known_reviews, known_syntheses
    )
    agents_html = m_renderer.render(agents_txt, strip_first_h1=True)
    h_renderer = MarkdownRenderer(
        ROOT / "HISTORY.md", 1, out_dir, known_entries, known_reviews, known_syntheses
    )
    history_html = h_renderer.render(history_txt, strip_first_h1=True)
    m_toc_lis = "".join(
        f'<li class="toc-{lvl}"><a href="#{hid}">{dummy_renderer.render_inline(ht)}</a></li>'
        for lvl, hid, ht in m_renderer.toc
    ) + '<li class="toc-2"><a href="#history">Milestone history</a></li>'
    meth_html = (
        render_head(f"Methodology & Verification | {SITE_TITLE}", "Standing scientific workflow, verification tiers, numerical rigor gates, and milestone history.", "../")
        + '\n<body class="detail-page">\n'
        + render_header("../", "methodology")
        + f"""
<main id="main" class="container">
  <nav class="breadcrumbs" aria-label="Breadcrumb">
    <a href="../">All entries</a>
    <span aria-hidden="true">/</span>
    <span>Methodology</span>
  </nav>
  <header class="article-header">
    <h1>Methodology &amp; verification</h1>
    <p class="article-meta">
      <span>Write &rarr; verify &rarr; cross-model audit &rarr; harden</span>
      <a href="{REPO_URL}/blob/main/AGENTS.md" target="_blank" rel="noopener">AGENTS.md</a>
      <a href="{REPO_URL}/blob/main/HISTORY.md" target="_blank" rel="noopener">HISTORY.md</a>
    </p>
  </header>
  <div class="article-layout">
    <aside class="article-sidebar">
      <nav class="sidebar-section page-toc" style="border-top:0;padding-top:0;" aria-label="On this page">
        <h2>On this page</h2>
        <ul>{m_toc_lis}</ul>
      </nav>
    </aside>
    <article class="article-body prose">
      {agents_html}
      <hr>
      <h2 id="history">Milestone history</h2>
      {history_html}
    </article>
  </div>
</main>
"""
        + render_footer("../", git_sha, "AGENTS.md")
        + "\n</body>\n</html>\n"
    )
    (out_dir / "methodology").mkdir(parents=True, exist_ok=True)
    (out_dir / "methodology" / "index.html").write_text(meth_html, encoding="utf-8")

    # 5. Build Home Catalogue (docs/index.html)
    audited_total = sum(1 for e in entries if e.status_tier == "full")
    pending_total = sum(1 for e in entries if e.status_tier == "partial")
    draft_total = sum(1 for e in entries if e.status_tier == "none")

    track_order_map = {t.slug: f"{i:02d}" for i, t in enumerate(tracks)}
    # Default order: newest first (date desc, entry num desc)
    entries_sorted = sorted(
        entries,
        key=lambda e: (e.date, int(e.num) if e.num.isdigit() else 0, e.track),
        reverse=True,
    )

    cat_options = ['<option value="all">All categories</option>']
    for t in tracks:
        cat_options.append(
            f'<option value="{html.escape(t.slug)}">{html.escape(t.short_name)} ({t.entry_count})</option>'
        )

    status_options = [
        '<option value="all">All statuses</option>',
        f'<option value="full">Audited &amp; hardened ({audited_total})</option>',
    ]
    if pending_total:
        status_options.append(f'<option value="partial">Verified · pending audit ({pending_total})</option>')
    if draft_total:
        status_options.append(f'<option value="none">Draft / exploratory ({draft_total})</option>')

    row_blocks: list[str] = []
    for e in entries_sorted:
        title_html = dummy_renderer.render_inline(e.title)
        summary_html = dummy_renderer.render_inline(e.summary_md)
        search_blob = " ".join([
            e.track, e.track_short, e.track_full, e.num, f"entry {e.num}",
            e.title, e.summary_md, e.audit_text, e.date, e.status_label,
        ]).lower()
        search_blob = re.sub(r"\s+", " ", search_blob)

        links = [f'<a href="entries/{e.track}/{e.stem}/">Read entry</a>']
        if e.review_slug:
            links.append(f'<a href="reviews/{e.review_slug}/">{html.escape(e.audit_text or "Review")}</a>')
        elif e.audit_text and e.status_tier == "full":
            links.append(f'<a href="reviews/">{html.escape(e.audit_text)}</a>')
        if e.script_rel:
            links.append(
                f'<a href="{REPO_URL}/blob/main/{e.script_rel}" target="_blank" rel="noopener">Code</a>'
            )

        meta_parts = [f'<span>{html.escape(e.track_short)}</span>', f'<span>Entry {e.num}</span>']
        if e.date:
            meta_parts.append(f'<span>{html.escape(e.date)}</span>')
        if e.figure_count:
            meta_parts.append(f'<span>{e.figure_count} {"figure" if e.figure_count == 1 else "figures"}</span>')
        meta_joined = '<span class="meta-sep">·</span>'.join(meta_parts)

        row_blocks.append(f"""<article class="result-row" data-category="{html.escape(e.track)}" data-category-order="{track_order_map[e.track]}" data-status="{e.status_tier}" data-date="{html.escape(e.date)}" data-num="{int(e.num) if e.num.isdigit() else 0}" data-search="{html.escape(search_blob)}">
  <div class="result-main">
    <div class="result-meta">{meta_joined}</div>
    <h2 class="result-title"><a href="entries/{e.track}/{e.stem}/">{title_html}</a></h2>
    <div class="result-summary">{summary_html}</div>
  </div>
  <div class="result-side">
    <span class="status" data-status="{e.status_tier}">{html.escape(e.status_label)}</span>
    <div class="result-links">{''.join(links)}</div>
  </div>
</article>""")

    meta_chunks = [
        f"<span>{len(entries)} research entries</span>",
        f"<span>{audited_total} audited &amp; hardened</span>",
    ]
    if pending_total:
        meta_chunks.append(f"<span>{pending_total} pending audit</span>")
    meta_chunks.extend([
        f"<span>{total_reviews} peer reviews</span>",
        f"<span>{len(tracks)} categories</span>",
    ])
    intro_meta_html = '<span class="sep">·</span>'.join(meta_chunks)

    index_html = (
        render_head(f"{SITE_TITLE} — marcelolx/math", SITE_SUBTITLE, "")
        + '\n<body class="index-page">\n'
        + render_header("", "entries")
        + f"""
<main id="main" class="container">
  <section class="intro" aria-labelledby="collection-title">
    <h1 id="collection-title" class="intro-title">{SITE_TITLE}</h1>
    <p class="intro-description">{SITE_SUBTITLE}</p>
    <p class="intro-meta">{intro_meta_html}</p>
  </section>

  <section class="catalogue-tools" aria-label="Filter research entries">
    <div class="filter-fields">
      <div class="filter-field search-field">
        <label for="filter-search">Search entries</label>
        <input id="filter-search" type="search" placeholder="Topic, entry number, physics, or method" autocomplete="off">
        <span class="search-key" aria-hidden="true">/</span>
      </div>
      <div class="filter-field">
        <label for="filter-category">Category</label>
        <select id="filter-category">
          {''.join(cat_options)}
        </select>
      </div>
      <div class="filter-field">
        <label for="filter-status">Audit status</label>
        <select id="filter-status">
          {''.join(status_options)}
        </select>
      </div>
    </div>
  </section>

  <div class="catalogue-summary">
    <div class="summary-left">
      <p id="results-count">{len(entries)} entries</p>
      <button id="clear-filters" class="text-button" type="button" hidden>Clear filters</button>
    </div>
    <div class="summary-right">
      <label class="sort-inline" for="filter-sort">
        Sort
        <select id="filter-sort">
          <option value="newest">Newest first</option>
          <option value="oldest">Oldest first</option>
          <option value="category">By category &amp; entry</option>
        </select>
      </label>
      <a href="syntheses/">Track syntheses &amp; design laws</a>
    </div>
  </div>

  <section id="result-list" class="result-list" aria-label="Research entries">
    {''.join(row_blocks)}
  </section>

  <section id="empty-state" class="empty-state" hidden>
    <h2>No matching entries</h2>
    <p>Try clearing the search query or switching category and audit status filters.</p>
    <button id="empty-reset" class="text-button" type="button">Reset all filters</button>
  </section>
</main>
"""
        + render_footer("", git_sha, "README.md")
        + '\n<script src="assets/site.js" defer></script>\n</body>\n</html>\n'
    )
    (out_dir / "index.html").write_text(index_html, encoding="utf-8")

    # Count total copied figures
    fig_root = out_dir / "assets" / "figures"
    fig_total = sum(1 for _ in fig_root.rglob("*.png")) if fig_root.exists() else 0
    return {
        "tracks": len(tracks),
        "entries": len(entries),
        "audited": audited_total,
        "reviews": len(review_files),
        "figures": fig_total,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the marcelolx/math GitHub Pages site.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs",
        help="Output directory (defaults to docs/).",
    )
    args = parser.parse_args()
    stats = build_site(args.out.resolve())
    print(
        f"Built site into {args.out}: "
        f"{stats['tracks']} categories, {stats['entries']} entries ({stats['audited']} audited), "
        f"{stats['reviews']} review pages, {stats['figures']} figures."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
