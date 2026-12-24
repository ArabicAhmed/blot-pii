"""Render a crisp 1200x630 'Ink on White Paper' social preview card for Blot-PII.

Outputs a 3x-supersampled (3600x1890 -> Lanczos 1200x630) PNG matching the warm
archival paper stock of `assets/benchmarks.png` and the three-bar Blot-PII mark.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Tuple

from PIL import Image, ImageDraw, ImageFont


# 100% Monochrome "Ink on White Paper" editorial palette
BG_OUTER = "#F4F2EC"
BG_SHEET = "#FAF9F5"
BG_LEDGER = "#F6F4EE"
BG_WHITE = "#FFFFFF"
BG_PILL = "#EFECE4"

INK = "#111110"
INK_BODY = "#191918"
INK_TAGLINE = "#2B2A27"
INK_PILL = "#4A4842"
INK_MUTED = "#6B6860"
INK_SUBTLE = "#858178"
INK_FOOTER = "#5E5B54"

BORDER_SHEET = "#DCD9CF"
BORDER_PILL = "#DBD7CC"
BORDER_CARD = "#D8D5CB"
RULE = "#E6E3DA"

BLOT_BG = "#111110"
BLOT_FG = "#FAF9F5"

SCALE = 3
WIDTH = 1200
HEIGHT = 630

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_TARGETS = (
    REPO_ROOT / "assets/social_card.png",
    REPO_ROOT / "demo/web/assets/social_card.png",
)


def _load_font(candidates: Iterable[str], size_px: float) -> ImageFont.FreeTypeFont:
    font_dirs = (
        Path("C:/Windows/Fonts"),
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation"),
        Path("/System/Library/Fonts"),
    )
    px = max(1, int(round(size_px)))
    for name in candidates:
        p = Path(name)
        if p.is_file():
            return ImageFont.truetype(str(p), px)
        for d in font_dirs:
            fp = d / name
            if fp.is_file():
                return ImageFont.truetype(str(fp), px)
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            continue
    return ImageFont.load_default()


def _s(v: float) -> int:
    return int(round(v * SCALE))


def _draw_brand_mark(draw: ImageDraw.ImageDraw, x: float, y: float, size: float = 50.0) -> None:
    """Draw Blot-PII's three horizontal black ink bars on a crisp framed white tile."""
    draw.rounded_rectangle(
        [_s(x), _s(y), _s(x + size), _s(y + size)],
        radius=_s(11),
        fill=BG_WHITE,
        outline=INK,
        width=_s(2),
    )
    # Exact proportions from index.html 32x32 SVG: M6 7h14v4H6zm0 7h20v4H6zm0 7h16v4H6z
    unit = size / 32.0
    for bx, by, bw, bh in (
        (6.0, 7.0, 14.0, 4.0),
        (6.0, 14.0, 20.0, 4.0),
        (6.0, 21.0, 16.0, 4.0),
    ):
        draw.rounded_rectangle(
            [
                _s(x + bx * unit),
                _s(y + by * unit),
                _s(x + (bx + bw) * unit),
                _s(y + (by + bh) * unit),
            ],
            radius=_s(1.5),
            fill=INK,
        )


def _draw_inline_specimen(
    draw: ImageDraw.ImageDraw,
    tokens: List[Tuple[str, str]],
    start_x: float,
    y_mid: float,
    font_body: ImageFont.FreeTypeFont,
    font_blot: ImageFont.FreeTypeFont,
) -> float:
    """Render mixed plain text and solid black-ink redaction blocks on one line."""
    cursor = float(_s(start_x))
    mid_y = _s(y_mid)
    blot_h = _s(28)
    pad_x = _s(9)
    gap_x = _s(3)
    blot_r = _s(4)

    for idx, (kind, text) in enumerate(tokens):
        if kind == "text":
            draw.text((cursor, mid_y - _s(1)), text, font=font_body, fill=INK_BODY, anchor="lm")
            cursor += draw.textlength(text, font=font_body)
        elif kind == "blot":
            if idx > 0:
                cursor += gap_x
            tw = draw.textlength(text, font=font_blot)
            box_w = tw + 2 * pad_x
            x0 = cursor
            x1 = cursor + box_w
            y0 = mid_y - blot_h // 2
            y1 = y0 + blot_h
            draw.rounded_rectangle([x0, y0, x1, y1], radius=blot_r, fill=BLOT_BG)
            draw.text(((x0 + x1) / 2.0, mid_y), text, font=font_blot, fill=BLOT_FG, anchor="mm")
            cursor = x1 + gap_x
    return cursor / SCALE


def render_social_card_image() -> Image.Image:
    W, H = _s(WIDTH), _s(HEIGHT)
    img = Image.new("RGBA", (W, H), BG_OUTER)
    draw = ImageDraw.Draw(img)

    font_bold = _load_font(("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"), 44 * SCALE)
    font_semi = _load_font(("seguisb.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"), 14.5 * SCALE)
    font_semi_row = _load_font(("seguisb.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"), 15 * SCALE)
    font_tagline = _load_font(("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"), 21 * SCALE)
    font_subline = _load_font(("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"), 15.5 * SCALE)
    font_body = _load_font(("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"), 18.5 * SCALE)
    font_sub = _load_font(("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"), 12.5 * SCALE)
    font_footer = _load_font(("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"), 14.5 * SCALE)
    font_mono_row = _load_font(("CascadiaMono.ttf", "consolab.ttf", "DejaVuSansMono-Bold.ttf"), 14.5 * SCALE)
    font_mono_blot = _load_font(("CascadiaMono.ttf", "consolab.ttf", "DejaVuSansMono-Bold.ttf"), 12.5 * SCALE)
    font_mono_footer = _load_font(("CascadiaMono.ttf", "consola.ttf", "DejaVuSansMono.ttf"), 14.5 * SCALE)

    # Outer archival paper sheet
    draw.rounded_rectangle(
        [_s(36), _s(28), _s(1164), _s(602)],
        radius=_s(18),
        fill=BG_SHEET,
        outline=BORDER_SHEET,
        width=_s(1.5),
    )

    # Header lockup: Brand mark + Title + Right metadata pill
    _draw_brand_mark(draw, 76, 68, size=50)
    draw.text((_s(142), _s(93)), "Blot-PII", font=font_bold, fill=INK, anchor="lm")

    pill_text = "598M  ·  11 Languages  ·  Apache 2.0"
    pill_tw = draw.textlength(pill_text, font=font_semi)
    pill_w = pill_tw + _s(36)
    pill_x1 = _s(1124)
    pill_x0 = pill_x1 - pill_w
    pill_y0, pill_y1 = _s(76), _s(110)
    draw.rounded_rectangle(
        [pill_x0, pill_y0, pill_x1, pill_y1],
        radius=_s(8),
        fill=BG_PILL,
        outline=BORDER_PILL,
        width=_s(1),
    )
    draw.text(
        ((pill_x0 + pill_x1) / 2.0, (pill_y0 + pill_y1) / 2.0),
        pill_text,
        font=font_semi,
        fill=INK_PILL,
        anchor="mm",
    )

    # Tagline + subline
    draw.text(
        (_s(76), _s(146)),
        "Multilingual PII & secret redaction with runtime policy control.",
        font=font_tagline,
        fill=INK_TAGLINE,
        anchor="lm",
    )
    draw.text(
        (_s(76), _s(180)),
        "One checkpoint  ·  Keep public context intact, or blot full identifiers on demand.",
        font=font_subline,
        fill=INK_MUTED,
        anchor="lm",
    )

    # Specimen card (clipped cleanly to rounded rectangle mask for razor-sharp corners)
    cx0, cy0, cx1, cy1 = _s(76), _s(214), _s(1124), _s(514)
    cr = _s(12)
    card_w, card_h = cx1 - cx0, cy1 - cy0

    card_layer = Image.new("RGBA", (card_w, card_h), BG_WHITE)
    cd = ImageDraw.Draw(card_layer)

    ledger_w = _s(210)  # x=76..286
    # Left ledger background + 2.5px top ink accent
    cd.rectangle([0, 0, ledger_w, card_h], fill=BG_LEDGER)
    cd.rectangle([0, 0, ledger_w, _s(2.5)], fill=INK)

    # Vertical and horizontal hairline dividers
    cd.line([(ledger_w, 0), (ledger_w, card_h)], fill=RULE, width=_s(1))
    cd.line([(0, _s(100)), (card_w, _s(100))], fill=RULE, width=_s(1))
    cd.line([(0, _s(200)), (card_w, _s(200))], fill=RULE, width=_s(1))

    mask = Image.new("L", (card_w, card_h), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=cr, fill=255)
    img.paste(card_layer, (cx0, cy0), mask)

    # Crisp outer card border
    draw.rounded_rectangle(
        [cx0, cy0, cx1, cy1],
        radius=cr,
        fill=None,
        outline=BORDER_CARD,
        width=_s(1.2),
    )

    # Row 1: Original (y_mid = 264)
    draw.text((_s(98), _s(254)), "Original", font=font_semi_row, fill=INK_FOOTER, anchor="lm")
    draw.text((_s(98), _s(275)), "Unredacted input", font=font_sub, fill=INK_SUBTLE, anchor="lm")
    draw.text(
        (_s(312), _s(264)),
        "Maya Chen (maya@hey.com) works at Acme Corp in Paris.",
        font=font_body,
        fill=INK_BODY,
        anchor="lm",
    )

    # Row 2: strict_private (y_mid = 364)
    draw.text((_s(98), _s(354)), "strict_private", font=font_mono_row, fill=INK, anchor="lm")
    draw.text((_s(98), _s(375)), "Default · 8 classes", font=font_sub, fill=INK_MUTED, anchor="lm")
    end_x_strict = _draw_inline_specimen(
        draw,
        [
            ("blot", "PRIVATE_PERSON"),
            ("text", " ("),
            ("blot", "PRIVATE_EMAIL"),
            ("text", ") works at Acme Corp in Paris."),
        ],
        start_x=312,
        y_mid=364,
        font_body=font_body,
        font_blot=font_mono_blot,
    )

    # Row 3: broad_gdpr (y_mid = 464)
    draw.text((_s(98), _s(454)), "broad_gdpr", font=font_mono_row, fill=INK, anchor="lm")
    draw.text((_s(98), _s(475)), "Extended · 14 classes", font=font_sub, fill=INK_MUTED, anchor="lm")
    end_x_broad = _draw_inline_specimen(
        draw,
        [
            ("blot", "PRIVATE_PERSON"),
            ("text", " ("),
            ("blot", "PRIVATE_EMAIL"),
            ("text", ") works at "),
            ("blot", "ORGANIZATION"),
            ("text", " in "),
            ("blot", "LOCATION"),
            ("text", "."),
        ],
        start_x=312,
        y_mid=464,
        font_body=font_body,
        font_blot=font_mono_blot,
    )

    if max(end_x_strict, end_x_broad) > 1100:
        raise RuntimeError(
            f"Specimen text exceeded right card boundary: strict={end_x_strict:.1f}, broad={end_x_broad:.1f}"
        )

    # Footer strip
    draw.text(
        (_s(76), _s(558)),
        "PyTorch BF16   ·   ONNX 4-bit (395 MB)   ·   In-Browser WebGPU   ·   32k Context",
        font=font_footer,
        fill=INK_FOOTER,
        anchor="lm",
    )
    draw.text(
        (_s(1124), _s(558)),
        "ArabicAhmed/blot-pii",
        font=font_mono_footer,
        fill=INK,
        anchor="rm",
    )

    return img.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def render_social_card(targets: Iterable[Path]) -> None:
    final_img = render_social_card_image()
    target_list = list(targets)
    if not target_list:
        raise ValueError("No output paths provided.")

    first = target_list[0]
    first.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(str(first), format="PNG", optimize=True)
    raw = first.read_bytes()

    for path in target_list[1:]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)

    for path in target_list:
        print(f"Rendered Ink-on-Paper social card ({WIDTH}x{HEIGHT}) -> {path} ({len(raw):,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Blot-PII 1200x630 Ink-on-Paper social card PNG.")
    parser.add_argument(
        "--out",
        type=Path,
        nargs="+",
        default=None,
        help="Output PNG path(s). Defaults to repository asset directories.",
    )
    args = parser.parse_args()
    targets = args.out if args.out else list(DEFAULT_TARGETS)
    render_social_card(targets)


if __name__ == "__main__":
    main()
