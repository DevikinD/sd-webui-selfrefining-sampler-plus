"""Curve parsing / evaluation / SVG preview for Self-Refining Sampler+.

Direct port of the upstream node's curve utilities; the interactive canvas
editors are replaced by JSON control-point textboxes + presets + an SVG
preview (the runtime semantics are identical).
"""

import json

DEFAULT_SUBSTEPS_CURVE = json.dumps(
    [
        [0.0, 0.0],
        [0.08, 0.0],
        [0.10, 1.0],
        [0.28, 1.0],
        [0.32, 0.34],
        [0.70, 0.34],
        [0.74, 0.0],
        [1.0, 0.0],
    ]
)

DEFAULT_PERTURB_CURVE = json.dumps([[0.0, 1.0], [1.0, 1.0]])

SUBSTEPS_PRESETS = {
    "Paper": json.loads(DEFAULT_SUBSTEPS_CURVE),
    "Early": [[0.0, 1.0], [0.35, 1.0], [0.50, 0.0], [1.0, 0.0]],
    "Mid": [[0.0, 0.0], [0.15, 0.0], [0.35, 1.0], [0.65, 1.0], [0.85, 0.0], [1.0, 0.0]],
    "Flat": [[0.0, 0.5], [1.0, 0.5]],
    "Zero": [[0.0, 0.0], [1.0, 0.0]],
}

PERTURB_PRESETS = {
    "Full": [[0.0, 1.0], [1.0, 1.0]],
    "Decay": [[0.0, 1.0], [0.4, 0.85], [0.8, 0.35], [1.0, 0.1]],
    "Bell": [[0.0, 0.2], [0.35, 1.0], [0.65, 1.0], [1.0, 0.15]],
    "Ramp": [[0.0, 0.2], [1.0, 1.0]],
    "Zero": [[0.0, 0.0], [1.0, 0.0]],
}


def parse_curve_points(curve_str, default_val=1.0):
    """Parse a JSON list of [x, y] control points, sorted by x and clamped to [0, 1]."""
    if not curve_str or not isinstance(curve_str, str):
        return [(0.0, default_val), (1.0, default_val)]
    try:
        raw = json.loads(curve_str)
    except (json.JSONDecodeError, TypeError):
        return [(0.0, default_val), (1.0, default_val)]

    pts = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                x = max(0.0, min(1.0, float(item[0])))
                y = max(0.0, min(1.0, float(item[1])))
                pts.append((x, y))

    if not pts:
        return [(0.0, default_val), (1.0, default_val)]

    pts.sort(key=lambda p: p[0])
    dedup = []
    for x, y in pts:
        if dedup and abs(dedup[-1][0] - x) < 1e-6:
            dedup[-1] = (x, y)
        else:
            dedup.append((x, y))
    return dedup


def evaluate_curve(pts, t):
    """Evaluate a piecewise-linear curve at normalized position t in [0, 1]."""
    if len(pts) == 1:
        return pts[0][1]
    if t <= pts[0][0]:
        return pts[0][1]
    if t >= pts[-1][0]:
        return pts[-1][1]

    idx = len(pts) - 2
    for i in range(len(pts) - 1):
        if pts[i][0] <= t < pts[i + 1][0]:
            idx = i
            break

    x0, y0 = pts[idx]
    x1, y1 = pts[idx + 1]
    dx = max(1e-9, x1 - x0)
    u = (t - x0) / dx
    return y0 + u * (y1 - y0)


def evaluate_schedule(curve_str, total_steps, scale=1.0, as_int=False, default_val=1.0):
    """Sample a normalized [0, 1] curve across total_steps denoising steps and scale by `scale`."""
    if total_steps <= 0:
        return []
    pts = parse_curve_points(curve_str, default_val=default_val)
    denom = max(1, total_steps - 1)
    values = []
    for i in range(total_steps):
        t = i / denom if total_steps > 1 else 0.0
        y = evaluate_curve(pts, t) * scale
        if as_int:
            values.append(max(0, int(round(y))))
        else:
            values.append(max(0.0, float(y)))
    return values


def render_curve_svg(curve_str, *, scale=1.0, steps=20, color="#4ea8de", title=""):
    """Render a small static SVG preview (per-step bars + curve polyline)."""
    W, H = 320, 100
    pl, pr, pt, pb = 30, 8, 10, 16
    pw, ph = W - pl - pr, H - pt - pb

    pts = parse_curve_points(curve_str, default_val=1.0)
    n = max(2, int(steps))
    denom = max(1, n - 1)

    try:
        scale_f = float(scale)
    except (TypeError, ValueError):
        scale_f = 0.0
    has_scale = scale_f > 1e-6
    vmax = scale_f if has_scale else 1.0
    factor = scale_f if has_scale else 1.0

    vals = [max(0.0, evaluate_curve(pts, i / denom) * factor) for i in range(n)]
    colw = pw / float(n)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'style="width:100%;max-width:{W}px;display:block;background:#12151a;'
        f'border:1px solid #2e3440;border-radius:4px;">'
    ]

    for g in range(5):
        gy = pt + ph * g / 4.0
        parts.append(f'<line x1="{pl}" y1="{gy:.1f}" x2="{pl + pw}" y2="{gy:.1f}" stroke="#222731" stroke-width="1"/>')

    for idx, v in enumerate(vals):
        h = min(v, vmax) / vmax * ph
        bx = pl + idx * colw + 0.5
        parts.append(f'<rect x="{bx:.1f}" y="{pt + ph - h:.1f}" width="{max(1.0, colw - 1.0):.1f}" height="{h:.1f}" fill="{color}" fill-opacity="0.42"/>')

    poly = " ".join(f"{pl + (k / 100.0) * pw:.1f},{pt + (1.0 - evaluate_curve(pts, k / 100.0)) * ph:.1f}" for k in range(101))
    parts.append(f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="1.5"/>')

    if has_scale and vmax > 1.0 + 1e-4:
        ry = pt + (1.0 - 1.0 / vmax) * ph
        parts.append(f'<line x1="{pl}" y1="{ry:.1f}" x2="{pl + pw}" y2="{ry:.1f}" stroke="#e76f51" stroke-width="1" stroke-dasharray="4 3"/>')
        parts.append(f'<text x="{pl + pw - 2}" y="{ry - 2.0:.1f}" fill="#e76f51" font-size="8" text-anchor="end">1.0 (boost above)</text>')

    top_label = "0 (off)" if not has_scale else f"{vmax:g}"
    parts.append(f'<text x="{pl - 4}" y="{pt + 4}" fill="#7a8494" font-size="9" text-anchor="end">{top_label}</text>')
    parts.append(f'<text x="{pl - 4}" y="{pt + ph}" fill="#7a8494" font-size="9" text-anchor="end">0</text>')
    parts.append(f'<text x="{pl}" y="{H - 3}" fill="#7a8494" font-size="9">step 0</text>')
    parts.append(f'<text x="{pl + pw}" y="{H - 3}" fill="#7a8494" font-size="9" text-anchor="end">step {n - 1}</text>')
    if title:
        parts.append(f'<text x="{pl + 2}" y="{pt + 2}" fill="{color}" font-size="9">{title}</text>')

    parts.append("</svg>")
    return "<div style=\"margin:2px 0 6px 0;\">" + "".join(parts) + "</div>"
