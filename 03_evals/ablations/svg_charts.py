"""Zero-dependency pure-Python SVG chart generators for Stage 3 evaluation reports."""

from __future__ import annotations

import html
from collections.abc import Sequence

_FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
_BG = "#ffffff"
_PANEL_BG = "#f8fafc"
_BORDER = "#e2e8f0"
_GRID = "#e2e8f0"
_TEXT = "#0f172a"
_MUTED = "#475569"

PALETTE = (
    "#2563eb",  # Royal blue (Masked-DiT)
    "#f97316",  # Warm orange (Continuous-DDPM)
    "#10b981",  # Emerald (Constraint validity / Guidance)
    "#8b5cf6",  # Violet
    "#ec4899",  # Rose
)


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _nice_max(values: Sequence[float], default_max: float = 100.0) -> float:
    peak = max((float(v) for v in values), default=0.0)
    if peak <= 0.0:
        return default_max
    if default_max == 100.0:
        if peak <= 20.0:
            return 25.0
        if peak <= 45.0:
            return 50.0
        return 100.0
    # Generic nice ceiling for non-percentage charts
    mag = 10.0 ** int(len(str(int(max(1, peak)))) - 1)
    for mult in (1.0, 1.25, 1.5, 2.0, 2.5, 5.0, 10.0):
        ceil = mag * mult
        if ceil >= peak * 1.12:
            return ceil
    return peak * 1.2


def render_grouped_bar_svg(
    *,
    title: str,
    subtitle: str,
    categories: Sequence[str],
    series: Sequence[tuple[str, Sequence[float], str]],
    y_label: str = "Percentage (%)",
    y_max: float | None = 100.0,
    width: int = 860,
    height: int = 420,
    value_suffix: str = "%",
) -> str:
    """Render a publication-ready grouped vertical bar chart as clean SVG XML."""
    pad_l, pad_r, pad_t, pad_b = 72, 28, 92, 78
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_vals = [v for _, vals, _ in series for v in vals]
    ceiling = y_max if y_max is not None else _nice_max(all_vals, default_max=100.0)
    if ceiling <= 0.0:
        ceiling = 100.0

    n_cats = max(1, len(categories))
    n_series = max(1, len(series))
    group_w = plot_w / n_cats
    inner_w = group_w * 0.72
    bar_gap = 4.0 if n_series > 1 else 0.0
    bar_w = max(8.0, (inner_w - bar_gap * (n_series - 1)) / n_series)
    actual_group_w = n_series * bar_w + bar_gap * (n_series - 1)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">',
        f'  <rect width="{width}" height="{height}" fill="{_BG}" rx="10"/>',
        f'  <rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" '
        f'fill="{_PANEL_BG}" stroke="{_BORDER}" stroke-width="1" rx="4"/>',
        f'  <text x="{pad_l}" y="30" font-family="{_FONT}" font-size="17" font-weight="700" '
        f'fill="{_TEXT}">{_esc(title)}</text>',
        f'  <text x="{pad_l}" y="50" font-family="{_FONT}" font-size="12" '
        f'fill="{_MUTED}">{_esc(subtitle)}</text>',
    ]

    # Legend row
    lx = float(pad_l)
    ly = 70.0
    for name, _, color in series:
        parts.append(
            f'  <rect x="{lx:.1f}" y="{ly - 9:.1f}" width="12" height="12" rx="2" fill="{color}"/>'
        )
        parts.append(
            f'  <text x="{lx + 17:.1f}" y="{ly + 1:.1f}" font-family="{_FONT}" font-size="12" '
            f'font-weight="600" fill="{_TEXT}">{_esc(name)}</text>'
        )
        lx += 28.0 + len(name) * 7.2

    # Horizontal gridlines & Y ticks
    ticks = 5
    for i in range(ticks + 1):
        frac = i / ticks
        val = ceiling * frac
        y = pad_t + plot_h - frac * plot_h
        parts.append(
            f'  <line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" '
            f'stroke="{_GRID}" stroke-width="1" stroke-dasharray="{"none" if i == 0 else "3,3"}"/>'
        )
        parts.append(
            f'  <text x="{pad_l - 10}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-family="{_FONT}" font-size="11" fill="{_MUTED}">{val:.0f}</text>'
        )

    # Y-axis label
    cy = pad_t + plot_h / 2.0
    parts.append(
        f'  <text x="20" y="{cy:.1f}" transform="rotate(-90 20 {cy:.1f})" text-anchor="middle" '
        f'font-family="{_FONT}" font-size="12" font-weight="600" fill="{_MUTED}">'
        f"{_esc(y_label)}</text>"
    )

    # Bars and category labels
    for c_idx, cat in enumerate(categories):
        gx = pad_l + c_idx * group_w + (group_w - actual_group_w) / 2.0
        for s_idx, (_, vals, color) in enumerate(series):
            val = float(vals[c_idx]) if c_idx < len(vals) else 0.0
            clamped = max(0.0, min(val, ceiling))
            bh = (clamped / ceiling) * plot_h
            bx = gx + s_idx * (bar_w + bar_gap)
            by = pad_t + plot_h - bh
            if bh > 0.5:
                parts.append(
                    f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                    f'fill="{color}" rx="3"/>'
                )
            else:
                parts.append(
                    f'  <rect x="{bx:.1f}" y="{pad_t + plot_h - 2:.1f}" width="{bar_w:.1f}" '
                    f'height="2" fill="{color}" opacity="0.45"/>'
                )
            label_y = max(pad_t + 12.0, by - 5.0)
            parts.append(
                f'  <text x="{bx + bar_w / 2.0:.1f}" y="{label_y:.1f}" text-anchor="middle" '
                f'font-family="{_FONT}" font-size="10" font-weight="600" fill="{_TEXT}">'
                f"{val:.1f}{_esc(value_suffix)}</text>"
            )

        cx = pad_l + (c_idx + 0.5) * group_w
        label_lines = cat.split("\n")
        for line_i, line_text in enumerate(label_lines):
            parts.append(
                f'  <text x="{cx:.1f}" y="{pad_t + plot_h + 20 + line_i * 14:.1f}" '
                f'text-anchor="middle" font-family="{_FONT}" font-size="11" '
                f'font-weight="600" fill="{_TEXT}">{_esc(line_text)}</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_dual_line_svg(
    *,
    title: str,
    subtitle: str,
    x_labels: Sequence[str],
    left_title: str,
    left_series: Sequence[tuple[str, Sequence[float], str]],
    right_title: str,
    right_series: Sequence[tuple[str, Sequence[float], str]],
    x_axis_label: str = "Diffusion Sampling Steps",
    width: int = 940,
    height: int = 420,
) -> str:
    """Render a crisp two-panel line chart (e.g. Exact Solve % & Cell Acc % vs Steps)."""
    pad_t, pad_b = 98, 62
    pad_l, pad_r, mid_gap = 64, 28, 68
    panel_w = (width - pad_l - pad_r - mid_gap) / 2.0
    panel_h = height - pad_t - pad_b

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">',
        f'  <rect width="{width}" height="{height}" fill="{_BG}" rx="10"/>',
        f'  <text x="{pad_l}" y="30" font-family="{_FONT}" font-size="17" font-weight="700" '
        f'fill="{_TEXT}">{_esc(title)}</text>',
        f'  <text x="{pad_l}" y="50" font-family="{_FONT}" font-size="12" '
        f'fill="{_MUTED}">{_esc(subtitle)}</text>',
    ]

    # Shared legend from left_series
    lx = float(pad_l)
    ly = 72.0
    for name, _, color in left_series:
        parts.append(
            f'  <line x1="{lx:.1f}" y1="{ly - 3:.1f}" x2="{lx + 18:.1f}" y2="{ly - 3:.1f}" '
            f'stroke="{color}" stroke-width="3" stroke-linecap="round"/>'
        )
        parts.append(f'  <circle cx="{lx + 9:.1f}" cy="{ly - 3:.1f}" r="3.5" fill="{color}"/>')
        parts.append(
            f'  <text x="{lx + 24:.1f}" y="{ly + 1:.1f}" font-family="{_FONT}" font-size="12" '
            f'font-weight="600" fill="{_TEXT}">{_esc(name)}</text>'
        )
        lx += 38.0 + len(name) * 7.2

    panels = [
        (pad_l, left_title, left_series),
        (pad_l + panel_w + mid_gap, right_title, right_series),
    ]
    n_x = max(1, len(x_labels))

    for px, p_title, p_series in panels:
        vals = [v for _, ys, _ in p_series for v in ys]
        ceiling = _nice_max(vals, default_max=100.0)

        parts.append(
            f'  <text x="{px + panel_w / 2.0:.1f}" y="{pad_t - 10:.1f}" text-anchor="middle" '
            f'font-family="{_FONT}" font-size="13" font-weight="700" fill="{_TEXT}">'
            f"{_esc(p_title)}</text>"
        )
        parts.append(
            f'  <rect x="{px:.1f}" y="{pad_t}" width="{panel_w:.1f}" height="{panel_h}" '
            f'fill="{_PANEL_BG}" stroke="{_BORDER}" stroke-width="1" rx="4"/>'
        )

        # Y gridlines
        for i in range(6):
            frac = i / 5.0
            y = pad_t + panel_h - frac * panel_h
            val = ceiling * frac
            parts.append(
                f'  <line x1="{px:.1f}" y1="{y:.1f}" x2="{px + panel_w:.1f}" y2="{y:.1f}" '
                f'stroke="{_GRID}" stroke-width="1" '
                f'stroke-dasharray="{"none" if i == 0 else "3,3"}"/>'
            )
            parts.append(
                f'  <text x="{px - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" '
                f'font-family="{_FONT}" font-size="11" fill="{_MUTED}">{val:.0f}%</text>'
            )

        # X ticks & gridlines
        x_coords: list[float] = []
        for idx, xlabel in enumerate(x_labels):
            frac = idx / max(1, n_x - 1) if n_x > 1 else 0.5
            x = px + 22.0 + frac * max(1.0, panel_w - 44.0)
            x_coords.append(x)
            parts.append(
                f'  <line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + panel_h}" '
                f'stroke="{_GRID}" stroke-width="1" opacity="0.5"/>'
            )
            parts.append(
                f'  <text x="{x:.1f}" y="{pad_t + panel_h + 18:.1f}" text-anchor="middle" '
                f'font-family="{_FONT}" font-size="11" font-weight="600" fill="{_TEXT}">'
                f"{_esc(xlabel)}</text>"
            )

        parts.append(
            f'  <text x="{px + panel_w / 2.0:.1f}" y="{height - 16:.1f}" text-anchor="middle" '
            f'font-family="{_FONT}" font-size="11" font-weight="600" fill="{_MUTED}">'
            f"{_esc(x_axis_label)}</text>"
        )

        # Series polylines & markers
        for s_idx, (_, ys, color) in enumerate(p_series):
            pts: list[tuple[float, float, float]] = []
            for idx, x in enumerate(x_coords):
                val = float(ys[idx]) if idx < len(ys) else 0.0
                clamped = max(0.0, min(val, ceiling))
                y = pad_t + panel_h - (clamped / ceiling) * panel_h
                pts.append((x, y, val))

            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
            parts.append(
                f'  <polyline fill="none" stroke="{color}" stroke-width="2.6" '
                f'stroke-linejoin="round" stroke-linecap="round" points="{poly}"/>'
            )
            label_dy = -9.0 if s_idx == 0 else 15.0
            for x, y, val in pts:
                parts.append(
                    f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{_BG}" '
                    f'stroke="{color}" stroke-width="2.2"/>'
                )
                ly_txt = max(pad_t + 12.0, min(pad_t + panel_h - 4.0, y + label_dy))
                parts.append(
                    f'  <text x="{x:.1f}" y="{ly_txt:.1f}" text-anchor="middle" '
                    f'font-family="{_FONT}" font-size="9.5" font-weight="600" fill="{color}">'
                    f"{val:.1f}</text>"
                )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"
