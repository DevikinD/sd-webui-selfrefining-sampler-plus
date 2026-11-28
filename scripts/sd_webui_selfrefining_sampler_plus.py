import json

import gradio as gr

from lib_srp.curves import (
    DEFAULT_PERTURB_CURVE,
    DEFAULT_SUBSTEPS_CURVE,
    PERTURB_PRESETS,
    SUBSTEPS_PRESETS,
    parse_curve_points,
    render_curve_svg,
)
from lib_srp.forge_sampler import BASE_SAMPLER_CHOICES, SAMPLER_NAME, register_sampler
from lib_srp.settings import SrpSettings

from modules import scripts
from modules.infotext_utils import PasteField
from modules.ui_components import InputAccordion

register_sampler()


def _compact_curve(curve_str: str) -> str:
    try:
        pts = parse_curve_points(curve_str, default_val=1.0)
        return json.dumps([[round(x, 4), round(y, 4)] for x, y in pts])
    except Exception:
        return str(curve_str)


class ScriptSelfRefiningSamplerPlus(scripts.Script):
    sorting_priority = 835
    section = "sampler"

    def title(self):
        return "Self-Refining Sampler+"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        with InputAccordion(True, label=self.title()) as enable:
            gr.HTML(
                "<p class='info'>Active when the sampling method is set to <b>"
                + SAMPLER_NAME
                + "</b>. Shapes the per-step Predict-and-Perturb self-refinement from "
                "<i>Self-Refining Video Sampling</i> (arXiv:2601.18577). Applies to txt2img, img2img and both Hires. fix passes. "
                "Each refinement substep costs one extra model evaluation.</p>"
            )

            with gr.Row():
                max_substeps = gr.Slider(minimum=0, maximum=20, step=1, value=3, label="Max Substeps / Step", info="extra Predict-and-Perturb evaluations at refined steps")
                perturb_strength_scale = gr.Slider(minimum=0.0, maximum=3.0, step=0.05, value=1.0, label="Perturb Strength Scale", info=">1.0 = Restart-style sigma boost")

            with gr.Row():
                substeps_preset = gr.Dropdown(choices=list(SUBSTEPS_PRESETS.keys()), value="Paper", label="Substeps Preset", scale=1)
                perturb_preset = gr.Dropdown(choices=list(PERTURB_PRESETS.keys()), value="Full", label="Perturb Preset", scale=1)
                preview_steps = gr.Slider(minimum=2, maximum=100, step=1, value=20, label="Preview Steps", scale=1)

            substeps_curve = gr.Textbox(value=DEFAULT_SUBSTEPS_CURVE, label="Substeps Curve (JSON [[x, y], ...] — y is a ratio of Max Substeps)", lines=2)
            perturb_curve = gr.Textbox(value=DEFAULT_PERTURB_CURVE, label="Perturb Curve (JSON [[x, y], ...] — y is scaled by Perturb Strength Scale)", lines=2)

            substeps_preview = gr.HTML(render_curve_svg(DEFAULT_SUBSTEPS_CURVE, scale=3.0, steps=20, color="#4ea8de", title="Substeps / Step"))
            perturb_preview = gr.HTML(render_curve_svg(DEFAULT_PERTURB_CURVE, scale=1.0, steps=20, color="#e76f51", title="Perturb / Step"))

            with gr.Row():
                uncertainty_metric = gr.Radio(choices=["l1_mean", "l2_norm"], value="l1_mean", label="Uncertainty Metric")

            with gr.Row():
                uncertainty_threshold = gr.Slider(minimum=0.0, maximum=2.0, step=0.01, value=0.25, label="Uncertainty Threshold", info="regions with a smaller delta are locked between substeps; 0 disables masking")
                certain_percentage = gr.Slider(minimum=0.0, maximum=1.0, step=0.001, value=0.999, label="Certain Percentage", info="stop substeps early once this fraction of regions is certain")

            with gr.Row():
                base_sampler = gr.Dropdown(choices=BASE_SAMPLER_CHOICES, value="Euler", label="Base Sampler", info="steps sigma_i -> sigma_i+1; unrefined spans run as one call to keep multistep history")
                pp_seed = gr.Number(value=-1, precision=0, label="P&P Seed", info="-1 = derive from the generation seed")

            with gr.Row():
                verbose = gr.Checkbox(value=False, label="Verbose Logging")
                apply_hr = gr.Checkbox(value=True, label="Apply in Hires. fix")

        def _apply_preset(name, presets, fallback):
            try:
                return json.dumps(presets.get(name) or fallback)
            except Exception:
                return json.dumps(fallback)

        substeps_preset.change(
            fn=lambda name: _apply_preset(name, SUBSTEPS_PRESETS, json.loads(DEFAULT_SUBSTEPS_CURVE)),
            inputs=[substeps_preset],
            outputs=[substeps_curve],
            queue=False,
            show_progress=False,
        )
        perturb_preset.change(
            fn=lambda name: _apply_preset(name, PERTURB_PRESETS, json.loads(DEFAULT_PERTURB_CURVE)),
            inputs=[perturb_preset],
            outputs=[perturb_curve],
            queue=False,
            show_progress=False,
        )

        def _update_previews(sub_json, per_json, msub, pscale, n):
            n = int(n or 20)
            return (
                render_curve_svg(sub_json, scale=float(msub or 0.0), steps=n, color="#4ea8de", title="Substeps / Step"),
                render_curve_svg(per_json, scale=float(pscale or 0.0), steps=n, color="#e76f51", title="Perturb / Step"),
            )

        preview_inputs = [substeps_curve, perturb_curve, max_substeps, perturb_strength_scale, preview_steps]
        preview_outputs = [substeps_preview, perturb_preview]
        for comp in preview_inputs:
            comp.change(fn=_update_previews, inputs=preview_inputs, outputs=preview_outputs, queue=False, show_progress=False)

        self.infotext_fields = [
            PasteField(enable, "SRP Enabled"),
            PasteField(max_substeps, "SRP Max Substeps"),
            PasteField(perturb_strength_scale, "SRP Perturb Scale"),
            PasteField(substeps_curve, "SRP Substeps Curve"),
            PasteField(perturb_curve, "SRP Perturb Curve"),
            PasteField(uncertainty_metric, "SRP Metric"),
            PasteField(uncertainty_threshold, "SRP Threshold"),
            PasteField(certain_percentage, "SRP Certain Percentage"),
            PasteField(base_sampler, "SRP Base Sampler"),
            PasteField(pp_seed, "SRP Seed"),
            PasteField(verbose, "SRP Verbose"),
            PasteField(apply_hr, "SRP Apply Hires"),
        ]
        self.paste_field_names = [field.label for field in self.infotext_fields]

        return [
            enable,
            max_substeps,
            perturb_strength_scale,
            substeps_curve,
            perturb_curve,
            uncertainty_metric,
            uncertainty_threshold,
            certain_percentage,
            base_sampler,
            pp_seed,
            verbose,
            apply_hr,
        ]

    def process_before_every_sampling(self, p, enable, max_substeps, perturb_strength_scale, substeps_curve, perturb_curve, uncertainty_metric, uncertainty_threshold, certain_percentage, base_sampler, pp_seed, verbose, apply_hr, *args, **kwargs):
        if p.sampler_name != SAMPLER_NAME:
            return

        is_hr = bool(getattr(p, "is_hr_pass", False))
        enabled = bool(enable) and not (is_hr and not bool(apply_hr))

        _mt = float(uncertainty_threshold) if uncertainty_threshold is not None else 0.25
        _cp = float(certain_percentage) if certain_percentage is not None else 0.999
        _ps = float(perturb_strength_scale) if perturb_strength_scale is not None else 1.0
        _ms = int(max_substeps or 0)
        _seed = int(pp_seed) if pp_seed is not None else -1

        settings = SrpSettings(
            enabled=enabled,
            max_substeps=max(0, _ms) if enabled else 0,
            substeps_curve=str(substeps_curve or DEFAULT_SUBSTEPS_CURVE),
            perturb_strength_scale=max(0.0, _ps),
            perturb_curve=str(perturb_curve or DEFAULT_PERTURB_CURVE),
            uncertainty_metric=str(uncertainty_metric) if uncertainty_metric in ("l1_mean", "l2_norm") else "l1_mean",
            uncertainty_threshold=max(0.0, _mt),
            certain_percentage=min(1.0, max(0.0, _cp)),
            base_sampler=str(base_sampler) if base_sampler in BASE_SAMPLER_CHOICES else "Euler",
            seed=_seed,
            verbose=bool(verbose),
        )
        p.srp_settings = settings

        if not enabled:
            return

        p.extra_generation_params.update(
            {
                "SRP Enabled": True,
                "SRP Max Substeps": settings.max_substeps,
                "SRP Perturb Scale": round(settings.perturb_strength_scale, 4),
                "SRP Substeps Curve": _compact_curve(settings.substeps_curve),
                "SRP Perturb Curve": _compact_curve(settings.perturb_curve),
                "SRP Metric": settings.uncertainty_metric,
                "SRP Threshold": round(settings.uncertainty_threshold, 4),
                "SRP Certain Percentage": round(settings.certain_percentage, 4),
                "SRP Base Sampler": settings.base_sampler,
                "SRP Seed": settings.seed,
            }
        )
