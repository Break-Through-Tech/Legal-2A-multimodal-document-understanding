# ruff: noqa: E501  (long lines are CSS)
"""Shared pieces for the app pages: styles, icons, sample pages, and turning extracted JSON into tables."""

import base64
import html
import io
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ASSETS = Path(__file__).parent / "assets"
SAMPLES = Path(__file__).parent / "samples"

ICONS = {  # 24x24 stroke icons, inline because Material shortcodes do not render inside raw HTML
    "scan": '<path d="M6 3h8l4 4v14H6z"/><path d="M14 3v4h4"/><path d="M9 12h6M9 16h6"/>',
    "classify": '<rect x="4" y="4" width="7" height="7" rx="1"/><rect x="13" y="4" width="7" height="7" rx="1"/>'
    '<rect x="4" y="13" width="7" height="7" rx="1"/><rect x="13" y="13" width="7" height="7" rx="1"/>',
    "extract": '<path d="M9 4c-2 0-3 1-3 3v2c0 1-1 3-2 3 1 0 2 2 2 3v2c0 2 1 3 3 3"/>'
    '<path d="M15 4c2 0 3 1 3 3v2c0 1 1 3 2 3-1 0-2 2-2 3v2c0 2-1 3-3 3"/>',
    "review": '<path d="M12 3l7 3v6c0 4-3 7-7 9-4-2-7-5-7-9V6z"/><path d="M9 12l2 2 4-4"/>',
    "chart": '<path d="M5 20V10M12 20V4M19 20v-7"/>',
    "target": '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/>',
    "sliders": '<path d="M4 8h10M18 8h2M4 16h2M10 16h10"/><circle cx="16" cy="8" r="2"/><circle cx="8" cy="16" r="2"/>',
}

CSS = """<style>
.block-container { padding-top: 2.5rem; max-width: 1180px; }
h1, h2, h3 { letter-spacing: -0.02em; font-weight: 500; }
[data-testid="stSidebarNav"] a[aria-current="page"], [data-testid="stSidebarNav"] li a[aria-current="page"] {
    background: #111111; color: #fff; }
[data-testid="stSidebarNav"] a[aria-current="page"] * { color: #fff !important; }
[data-testid="stSidebarNavSeparator"] { display: none; }
.hero { display: grid; grid-template-columns: minmax(0, 1.4fr) minmax(0, 1fr); gap: 2rem; align-items: center;
        background: #fff; border: 1px solid #E4E0D8; border-radius: 20px; padding: 2.2rem 2.4rem; }
.eyebrow { font-size: .72rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; color: #8F6F24; }
.hero h1 { font-family: 'Source Serif 4', Georgia, serif; font-size: 2.7rem; line-height: 1.1; margin: .4rem 0 .8rem; padding: 0; }
.hero p { color: #5E5C57; font-size: 1.02rem; margin: 0; }
.flow { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .6rem; background: #F3F1EA;
        border-radius: 16px; padding: 1rem; }
.chip { position: relative; background: #fff; border: 1px solid #E4E0D8; border-radius: 12px; padding: .9rem .3rem;
        text-align: center; font-size: .8rem; font-weight: 600; }
.chip img, .stat img { width: 26px; height: 26px; display: block; margin: 0 auto .35rem; }
.chip:not(:last-child)::after { content: "→"; position: absolute; right: -.62rem; top: 50%; transform: translateY(-50%);
                                color: #8A8780; font-size: .8rem; z-index: 1; }
.stat { text-align: left; display: flex; gap: .9rem; align-items: center; background: #fff; border: 1px solid #E4E0D8;
        border-radius: 14px; padding: 1rem 1.1rem; }
.stat img { margin: 0; flex: none; }
[data-testid="stSidebarLogo"] { height: 3.2rem; margin-top: .5rem; max-width: 100%; }
.stat small { color: #6B6A66; text-transform: uppercase; letter-spacing: .08em; font-size: .66rem; font-weight: 700; }
.stat b { display: block; font-family: 'Source Serif 4', Georgia, serif; font-size: 1.9rem; font-weight: 500; line-height: 1.15; }
.stat em { color: #6B6A66; font-style: normal; font-size: .76rem; }
.feat { background: #fff; border: 1px solid #E4E0D8; border-radius: 14px; padding: 1.2rem 1.3rem; height: 100%; }
.feat h4 { font-family: 'Source Serif 4', Georgia, serif; font-weight: 500; margin: 0 0 .4rem; font-size: 1.15rem; padding: 0; }
.feat p { color: #5E5C57; font-size: .92rem; margin: 0; }
.conf { position: relative; height: 10px; background: #E4E0D4; border-radius: 6px; margin-top: .4rem; }
.conf > i { position: absolute; inset: 0 auto 0 0; border-radius: 6px; }
.conf > u { position: absolute; top: -4px; bottom: -4px; width: 2px; background: #111; }
.conf-scale { position: relative; height: 1.1rem; font-size: .72rem; color: #6B6A66; margin-bottom: .4rem; }
.conf-scale span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
.st-key-banner [data-testid="stAlert"] { border-radius: 14px; padding: 1rem 1.2rem; }
.st-key-banner [data-testid="stAlert"] p { font-size: 1.25rem; font-weight: 600; }
.st-key-banner [data-testid="stAlert"] li { font-size: 1rem; font-weight: 400; }
@media (max-width: 760px) {
  .hero { grid-template-columns: 1fr; padding: 1.4rem; }
  .hero h1 { font-size: 2rem; }
  .flow { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .chip::after { display: none; }
}

/* ---- motion: CSS only, every animation ends in the normal style, so "reduce" simply switches them off ---- */
@keyframes fade-up { from { opacity: 0; transform: translateY(12px); } }
@keyframes glow { 0%, 100% { background: #fff; border-color: #E4E0D8; } 40% { background: #F6EBD0; border-color: #8F6F24; } }
@keyframes fill { from { transform: scaleX(0); } }
@keyframes slide-in { from { opacity: 0; transform: translateX(-14px); } }
@keyframes row-in { from { opacity: 0; transform: translateY(6px); } }
@keyframes sweep { from { top: 0; } to { top: calc(100% - 3px); } }
@keyframes pulse { 50% { box-shadow: 0 0 0 5px rgba(143, 111, 36, .18); } }
.hero { animation: fade-up .45s ease-out both; }
.stat, .feat, [class*="st-key-sample_"] { animation: fade-up .45s ease-out both; transition: transform .18s ease, box-shadow .18s ease; }
.stat:hover, .feat:hover, [class*="st-key-sample_"]:hover { transform: translateY(-3px); box-shadow: 0 8px 20px rgba(17, 17, 17, .08); }
.chip { animation: glow .55s ease-out both; }
.chip:nth-child(1) { animation-delay: .35s; } .chip:nth-child(2) { animation-delay: .55s; }
.chip:nth-child(3) { animation-delay: .75s; } .chip:nth-child(4) { animation-delay: .95s; }
.conf > i { transform-origin: left; animation: fill .55s ease-out both; }
.st-key-banner { animation: slide-in .4s ease-out both; }
.fields { width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #E4E0D8; border-radius: 12px; overflow: hidden; font-size: .92rem; }
.fields th { text-align: left; background: #EFECE4; font-weight: 600; font-size: .78rem; padding: .5rem .8rem; }
.fields td { padding: .45rem .8rem; border-top: 1px solid #EEEBE3; vertical-align: top; overflow-wrap: anywhere; }
.fields td:first-child { color: #5E5C57; width: 38%; }
.fields tbody tr { animation: row-in .25s ease-out both; animation-delay: calc(min(var(--i), 10) * 30ms); }
.fields-title { font-size: .85rem; color: #5E5C57; margin: .9rem 0 .3rem; font-weight: 600; }
.scan { position: relative; overflow: hidden; border-radius: 10px; border: 1px solid #E4E0D8; background: #fff; }
.scan img { display: block; width: 100%; }
.scan::after { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 3px;
               background: linear-gradient(90deg, transparent, #8F6F24, transparent); box-shadow: 0 0 14px 2px #8F6F24;
               }
.steps { display: flex; flex-direction: column; gap: .5rem; }
.step { display: flex; align-items: center; gap: .7rem; padding: .7rem 1rem; border: 1px solid #E4E0D8; border-radius: 12px;
        background: #fff; color: #8A8780; font-weight: 500; transition: color .2s, border-color .2s; }
.step b { display: inline-flex; width: 1.5rem; height: 1.5rem; border-radius: 50%; align-items: center; justify-content: center;
          background: #EFECE4; font-size: .78rem; }
.step.done { color: #111; } .step.done b { background: #8F6F24; color: #fff; }
.step.active { color: #111; border-color: #8F6F24; animation: pulse 1.4s ease-in-out infinite; } .step.active b { background: #111; color: #fff; }
.step.skipped { opacity: .5; text-decoration: line-through; }

/* ---- Review: upload zone ---- */
@keyframes drop-in { from { opacity: 0; transform: translateY(-26px) scale(.97); } }
@keyframes show { to { opacity: 1; } }
@keyframes breathe { 50% { outline-offset: 9px; } }
.st-key-uploader { gap: 0; position: relative; }
.st-key-uploader [data-testid="stFileUploaderDropzone"] {
    min-height: 320px; flex-direction: column; justify-content: flex-end; align-items: center; gap: .5rem; padding: 1.4rem;
    border: 2px dashed #B8923A; border-radius: 20px; background: linear-gradient(180deg, #FFFDF8, #fff);
    transition: box-shadow .25s ease, border-color .25s ease, background .25s ease; }
.st-key-uploader [data-testid="stFileUploaderDropzone"]:hover { box-shadow: 0 10px 30px rgba(143, 111, 36, .16); border-color: #8F6F24; }
.st-key-uploader [data-testid="stFileUploaderDropzoneInstructions"] { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
.st-key-uploader [data-testid="stFileUploaderDropzone"] button { background: #111; color: #fff; border: 0; border-radius: 10px; }
/* a file is being dragged over: Streamlit adds an unmarked extra element to the zone, so :has() can see it without any script */
.st-key-uploader [data-testid="stFileUploaderDropzone"]:has(> div:not([data-testid])) {
    background: #FBF3DF; border-color: #8F6F24; outline: 2px dashed #8F6F24; outline-offset: 3px;
    box-shadow: 0 0 0 6px rgba(184, 146, 58, .18), 0 16px 40px rgba(143, 111, 36, .28); animation: breathe 1s ease-in-out infinite; }
.st-key-uploader > [data-testid="stElementContainer"]:first-child { position: absolute; inset: 0 0 4.6rem 0; z-index: 1; pointer-events: none; }
.st-key-uploader [data-testid="stFileUploaderDropzone"] > div:not([data-testid]) { visibility: hidden; }
.dz-art { height: 100%; padding-top: 1.4rem; box-sizing: border-box; display: flex; flex-direction: column; align-items: center; justify-content: center;
          text-align: center; }
.dz-art h3 { font-family: 'Source Serif 4', Georgia, serif; font-size: 1.5rem; margin: .6rem 0 .2rem; padding: 0; }
.dz-art p { color: #6B6A66; font-size: .88rem; margin: 0; }
.papers { position: relative; width: 150px; height: 96px; }
.papers img { position: absolute; left: 50%; top: 0; width: 66px; height: 88px; margin-left: -33px; transform-origin: 50% 100%;
              filter: drop-shadow(0 3px 6px rgba(17, 17, 17, .12)); transition: transform .35s cubic-bezier(.2, .8, .3, 1); }
.papers img:nth-child(1) { transform: rotate(-5deg) translateX(-7px); }
.papers img:nth-child(2) { transform: translateY(-3px); }
.papers img:nth-child(3) { transform: rotate(5deg) translateX(7px); }
.st-key-uploader:hover .papers img:nth-child(1), .st-key-uploader:has(> div [data-testid="stFileUploaderDropzone"] > div:not([data-testid])) .papers img:nth-child(1) { transform: rotate(-16deg) translateX(-38px); }
.st-key-uploader:hover .papers img:nth-child(2), .st-key-uploader:has(> div [data-testid="stFileUploaderDropzone"] > div:not([data-testid])) .papers img:nth-child(2) { transform: translateY(-12px) scale(1.04); }
.st-key-uploader:hover .papers img:nth-child(3), .st-key-uploader:has(> div [data-testid="stFileUploaderDropzone"] > div:not([data-testid])) .papers img:nth-child(3) { transform: rotate(16deg) translateX(38px); }
.dz-slim { display: none; }
/* a page is loaded: shrink to a slim bar */
.st-key-uploader:has(.dz-loaded) .dz-art { display: none; }
.st-key-uploader:has(.dz-loaded) > [data-testid="stElementContainer"]:first-child { inset: 0; }
.st-key-uploader:has(.dz-loaded) .dz-slim { display: flex; height: 3.4rem; padding-left: 1.2rem; align-items: center; font-weight: 600; }
.st-key-uploader:has(.dz-loaded) [data-testid="stFileUploaderDropzone"] { min-height: 0; height: 3.4rem; flex-direction: row; justify-content: flex-end; padding: 0 .8rem; border-radius: 12px; background: #fff; }
/* sample thumbnails: real buttons with the page as their background */
.st-key-thumbs button { width: 104px; min-height: 0; height: 136px; padding: 0; position: relative; overflow: hidden; align-items: flex-end;
    background-size: cover; background-position: top center; border: 1px solid #E4E0D8; border-radius: 10px; color: #111;
    transition: transform .2s cubic-bezier(.2, .8, .3, 1), box-shadow .2s ease; }
.st-key-thumbs button > div { width: 100%; align-self: flex-end; }
.st-key-thumbs button p { white-space: normal; overflow: visible; text-overflow: clip; margin: 0; padding: .3rem .35rem; font-size: .7rem; font-weight: 600; line-height: 1.15; background: rgba(255, 255, 255, .92); }
.st-key-thumbs button:hover { transform: translateY(-5px) rotate(-2deg); box-shadow: 0 10px 22px rgba(17, 17, 17, .16); }
.st-key-thumbs [class*="st-key-thumb_"]:nth-child(even) button:hover { transform: translateY(-5px) rotate(2deg); }
.st-key-thumbs button[kind="primary"] { border: 2px solid #8F6F24; box-shadow: 0 0 0 3px rgba(143, 111, 36, .22); }
.scan { animation: drop-in .45s cubic-bezier(.2, .8, .3, 1) both; }
.scan::after { opacity: 0; animation: sweep 1.6s ease-in-out .45s infinite alternate, show 0s linear .45s forwards; }
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
</style>"""


def svg(name: str) -> str:
    """An <img> with the icon as a data URI, because st.html strips inline <svg> elements."""
    xml = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#8F6F24" stroke-width="1.7" '
        f'stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>'
    )
    return f'<img alt="" src="data:image/svg+xml;base64,{base64.b64encode(xml.encode()).decode()}">'


def stat_card(icon: str, label: str, value: str, note: str) -> str:
    return f'<div class="stat">{svg(icon)}<div><small>{label}</small><b>{value}</b><em>{note}</em></div></div>'


def samples() -> list[Path]:
    """Sample pages shipped with the app, named CLASS_id.png."""
    return sorted(SAMPLES.glob("*.png")) if SAMPLES.is_dir() else []


def sample_label(path: Path) -> str:
    return path.stem.rsplit("_", 1)[0].replace("_", " ").title()


def confidence_bar(confidence: float, threshold: float) -> str:
    colour = "#8F6F24" if confidence >= threshold else "#B3453F"
    return (
        f'<div class="conf"><i style="width:{confidence:.0%};background:{colour}"></i><u style="left:{threshold:.0%}"></u></div>'
        f'<div class="conf-scale"><span style="left:0%">0</span>'
        f'<span style="left:{threshold:.0%}">threshold {threshold:.2f}</span><span style="left:100%">1</span></div>'
    )


def flatten(data, path: str = "") -> list[tuple[str, object]]:
    """Every leaf of the JSON as (path, value), e.g. ('items[1].price', '9.50'). Used for the CSV."""
    if isinstance(data, dict):
        return [leaf for key, value in data.items() for leaf in flatten(value, f"{path}.{key}" if path else key)]
    if isinstance(data, list):
        return [leaf for i, value in enumerate(data) for leaf in flatten(value, f"{path}[{i}]")] or [(path, "")]
    return [(path, "" if data is None else data)]


def field_tables(data: dict) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """(single values as Field/Value rows, one table per list of records). Other nested values become dotted fields."""
    singles, tables = [], {}

    def walk(value, path):
        if isinstance(value, dict):
            for key, inner in value.items():
                walk(inner, f"{path}.{key}" if path else key)
        elif isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
            tables[path] = pd.json_normalize(value).astype(object).where(lambda frame: frame.notna(), "")
        elif isinstance(value, list):
            singles.append((path, ", ".join(map(str, value))))
        else:
            singles.append((path, "" if value is None else str(value)))

    walk(data, "")
    return pd.DataFrame(singles, columns=["Field", "Value"]), tables


def pretty(path: str) -> str:
    """'latestPatent.date' -> 'Latest patent · Date'. Display only: the JSON and CSV keep the original keys."""
    parts = []
    for part in re.sub(r"\[\d+\]", "", path).split("."):
        words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", part).replace("_", " ").strip().lower()
        parts.append(words[:1].upper() + words[1:])
    return " · ".join(parts)


def _table(headers: list[str], rows: list[list[str]], titles: list[str] | None = None) -> str:
    head = "".join(f"<th>{html.escape(name)}</th>" for name in headers)
    body = ""
    for i, row in enumerate(rows):
        first = f' title="{html.escape(titles[i])}"' if titles else ""
        cells = f"<td{first}>{html.escape(row[0])}</td>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row[1:])
        body += f'<tr style="--i:{i}">{cells}</tr>'
    return f'<table class="fields"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def fields_html(singles: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> str:
    """The extracted fields as tables with readable names (the original key shows on hover). Values are escaped."""
    out = ""
    if not singles.empty:
        out += _table(
            ["Field", "Value"],
            [[pretty(field), value] for field, value in singles.itertuples(index=False)],
            titles=singles.Field.tolist(),
        )
    for name, table in tables.items():
        out += f'<div class="fields-title">{html.escape(pretty(name))}</div>'
        out += _table(
            [pretty(column) for column in table.columns],
            [[str(v) for v in row] for row in table.itertuples(index=False)],
        )
    return out


def steps_html(active: int, skipped: tuple[int, ...] = ()) -> str:
    """The progress stepper; `active` is the step the code is on now, earlier steps are done."""
    names = ["Reading page", "Classifying", "Extracting", "Checking"]
    cells = ""
    for i, name in enumerate(names):
        state = "skipped" if i in skipped else "done" if i < active else "active" if i == active else ""
        cells += f'<div class="step {state}"><b>{i + 1}</b>{name}</div>'
    return f'<div class="steps">{cells}</div>'


def preview_html(image: Image.Image) -> str:
    """A small JPEG of the page with the scan line over it, shown while the page is processed."""
    thumb = image.convert("RGB")
    thumb.thumbnail((700, 700))
    buffer = io.BytesIO()
    thumb.save(buffer, format="JPEG", quality=80)
    return f'<div class="scan"><img alt="" src="data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}"></div>'


def _paper() -> str:
    xml = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 66 88"><rect x="1" y="1" width="64" height="86" rx="5" fill="#fff" '
        'stroke="#B8923A" stroke-width="2"/><path d="M12 18h30M12 30h42M12 40h42M12 50h42M12 60h28" stroke="#D9CBA6" '
        'stroke-width="3" stroke-linecap="round"/></svg>'
    )
    return f'<img alt="" src="data:image/svg+xml;base64,{base64.b64encode(xml.encode()).decode()}">'


def dropzone_html(loaded: bool) -> str:
    """The illustration and text laid over the real file uploader. st.html strips inline <svg>, so the sheets are data-URI images."""
    return (
        f'<div class="dz-art"><div class="papers">{_paper() * 3}</div>'
        "<h3>Drop a scanned page here</h3><p>PNG / JPG / TIF · up to 10 MB</p></div>"
        '<div class="dz-slim">Try another page</div>'
        f'<i class="dz-state{" dz-loaded" if loaded else ""}"></i>'
    )


@st.cache_data
def thumbnails_css(paths: tuple[str, ...]) -> str:
    """One rule per sample button that puts a small JPEG of the page behind its label."""
    rules = ""
    for path in paths:
        image = Image.open(path).convert("RGB")
        image.thumbnail((220, 300))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=75)
        data = base64.b64encode(buffer.getvalue()).decode()
        rules += (
            f'.st-key-thumb_{Path(path).stem} button {{ background-image: url("data:image/jpeg;base64,{data}"); }}\n'
        )
    return f"<style>{rules}</style>"
