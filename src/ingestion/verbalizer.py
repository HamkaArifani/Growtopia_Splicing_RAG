from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable

import mwparserfromhell

from src.config import PROCESSED_DIR, RAW_DIR

logger = logging.getLogger(__name__)

IGNORED_SECTIONS = frozenset({"possibilities", "trivia", "gallery"})

_HEADING_RE = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$")
_ITEM_TYPE_RE = re.compile(
    r"\bis\s+an?\s+splicable\s+(.+?)"
    r"(?=\s+(?:that|which|who)\b|[.;,]|$)",
    flags=re.IGNORECASE,
)


def _normalize_heading(raw: str) -> str:
    """Normalize a heading's display text for case-insensitive matching."""
    text = mwparserfromhell.parse(raw).strip_code()
    return re.sub(r"\s+", " ", text).strip().lower()


def strip_ignored_sections(wikitext: str) -> str:
    """Remove Possibilities, Trivia, and Gallery sections from wikitext.

    Any nested subsections under an ignored heading are removed as well. Other
    sections are preserved so callers can still process them if needed.
    """
    kept: list[str] = []
    skip_level: int | None = None

    for line in wikitext.splitlines(keepends=True):
        match = _HEADING_RE.match(line.strip())
        if match:
            level = len(match.group(1))
            heading = _normalize_heading(match.group(2))
            if skip_level is not None and level <= skip_level:
                skip_level = None
            if skip_level is None and heading in IGNORED_SECTIONS:
                skip_level = level
                continue
        if skip_level is None:
            kept.append(line)

    return "".join(kept)


def extract_recipe_splice(wikitext: str) -> tuple[str, str] | None:
    """Extract the two ingredients from the first ``{{RecipeSplice}}`` template.

    Returns ``None`` when no valid ``RecipeSplice`` template with two non-empty
    ingredients is present.
    """
    parsed = mwparserfromhell.parse(wikitext)
    for template in parsed.filter_templates(recursive=True):
        name = re.sub(r"[\s_]+", "", str(template.name)).lower()
        if name != "recipesplice":
            continue

        positional: list[tuple[int, str]] = []
        named: dict[str, str] = {}
        for param in template.params:
            param_name = str(param.name).strip()
            raw_value = str(param.value)
            if param_name.isdigit():
                positional.append((int(param_name), raw_value))
            else:
                named[param_name.lower()] = raw_value

        values = [value for _, value in sorted(positional)]
        if len(values) < 2:
            values = [
                named.get("seed1", ""),
                named.get("seed2", ""),
            ]

        cleaned = [
            re.sub(
                r"\s+",
                " ",
                mwparserfromhell.parse(value).strip_code(),
            ).strip()
            for value in values[:2]
        ]
        if len(cleaned) == 2 and all(cleaned):
            return cleaned[0], cleaned[1]
        return None

    return None


def _lead_section(wikitext: str) -> str:
    """Return wikitext before the first section heading."""
    lines: list[str] = []
    for line in wikitext.splitlines():
        if _HEADING_RE.match(line.strip()):
            break
        lines.append(line)
    return "\n".join(lines)


def extract_item_type(wikitext: str) -> str | None:
    """Extract the short item type from the cleaned intro sentence.

    Example: "The 3D Glasses is a splicable face item that was added..." ->
    ``"face item"``.
    """
    lead = _lead_section(strip_ignored_sections(wikitext))
    clean_intro = re.sub(r"\s+", " ", mwparserfromhell.parse(lead).strip_code()).strip()
    match = _ITEM_TYPE_RE.search(clean_intro)
    if not match:
        return None
    item_type = match.group(1).strip(" \t\n\r.,;:")
    return item_type or None


def _safe_filename(title: str) -> str:
    """Convert an item title into a filesystem-safe ``.txt`` filename."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", title).strip("._")
    return f"{name or 'item'}.txt"


def verbalize_item(item: dict[str, Any]) -> dict[str, Any] | None:
    """Verbalize one raw wiki item into a clean sentence record.

    Skips (and logs) pages without a valid ``{{RecipeSplice}}`` template.
    Returns a record with ``title``, ``url``, ``item_type``, ``ingredients``,
    ``text``, and ``file`` metadata, or ``None`` when skipped.
    """
    title = str(item.get("title", "")).strip()
    wikitext = str(item.get("wikitext", "") or "")
    url = str(item.get("url", "")).strip()

    recipe = extract_recipe_splice(strip_ignored_sections(wikitext))
    if recipe is None:
        logger.warning("Skipping %r: missing RecipeSplice template", title or "<untitled>")
        return None

    if not url:
        logger.warning("Page %r has no canonical URL in raw JSON", title)

    item_type = extract_item_type(wikitext)
    if item_type is None:
        logger.warning(
            "Could not extract item type for %r; falling back to 'splicable item'",
            title,
        )
        item_type = "item"

    ingredient_a, ingredient_b = recipe
    type_phrase = (
        item_type if item_type.lower().startswith("splicable") else f"splicable {item_type}"
    )
    text = (
        f"{title} is a {type_phrase}. "
        f"To splice {title}, combine {ingredient_a} and {ingredient_b}."
    )

    return {
        "title": title,
        "url": url,
        "item_type": item_type,
        "ingredients": [ingredient_a, ingredient_b],
        "text": text,
        "file": _safe_filename(title),
    }


def verbalize_items(items: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Verbalize raw items, returning ``(records, skipped_count)``."""
    records: list[dict[str, Any]] = []
    skipped = 0
    for item in items:
        record = verbalize_item(item)
        if record is None:
            skipped += 1
            continue
        records.append(record)
    return records, skipped


def load_raw_items(raw_path: Path) -> list[dict[str, Any]]:
    """Load raw items from a scraper payload JSON (or a bare list of items)."""
    with raw_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        items = payload.get("items", [])
    elif isinstance(payload, list):
        items = payload
    else:
        items = []
    return [item for item in items if isinstance(item, dict)]


def write_verbalized_outputs(
    records: list[dict[str, Any]], out_dir: Path = PROCESSED_DIR
) -> tuple[Path, Path]:
    """Write per-item ``.txt`` files and a metadata JSON mapping.

    Text files live in ``<out_dir>/verbalized/`` and the metadata mapping is
    written to ``<out_dir>/verbalized_metadata.json``.
    """
    txt_dir = out_dir / "verbalized"
    txt_dir.mkdir(parents=True, exist_ok=True)

    metadata: list[dict[str, Any]] = []
    for record in records:
        txt_path = txt_dir / record["file"]
        txt_path.write_text(record["text"] + "\n", encoding="utf-8")
        metadata.append(
            {
                "title": record["title"],
                "url": record["url"],
                "item_type": record["item_type"],
                "ingredients": record["ingredients"],
                "text": record["text"],
                "file": str(txt_path.relative_to(out_dir)),
            }
        )

    metadata_path = out_dir / "verbalized_metadata.json"
    payload = {
        "item_count": len(metadata),
        "items": metadata,
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return txt_dir, metadata_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verbalize scraped Growtopia Wiki items into plain text."
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=RAW_DIR / "splicable_items.json",
        help="Input raw scraper JSON path.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROCESSED_DIR,
        help="Output directory for verbalized txt files and metadata JSON.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print each verbalized item to stdout.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint: verbalize a raw JSON payload and write processed files."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = _parse_args()
    items = load_raw_items(args.raw)
    records, skipped = verbalize_items(items)
    txt_dir, metadata_path = write_verbalized_outputs(records, args.out_dir)

    print(
        f"Verbalized {len(records)} of {len(items)} items "
        f"({skipped} skipped) -> {txt_dir} and {metadata_path}"
    )
    if not args.quiet:
        for record in records:
            print("\n" + record["text"])
            print(f"URL: {record['url']}")


if __name__ == "__main__":
    main()
