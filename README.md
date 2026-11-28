# Self-Refining Sampler+ (for sd-webui-forge-classic / NEO)

A port of [**ComfyUI-SelfRefiningSamplerPlus**](https://github.com/Alex240z/ComfyUI-SelfRefiningSamplerPlus)
to **sd-webui-forge-classic (NEO branch)**, implementing the Predict-and-Perturb
(P&P) self-refinement sampler from
[*Self-Refining Video Sampling* (arXiv:2601.18577)](https://arxiv.org/html/2601.18577v1).

The port is focused on the **Anima** model (circlestone-labs/Anima — Cosmos-Predict2
DiT + Qwen3-0.6B text encoder + WanVAE), but works with any Forge model (untested): flow-matching
models (Anima, Flux, Qwen-Image, ...) are detected via the `CONST` predictor and use the
exact variance-preserving perturbation, while epsilon/v-prediction models use the
`sigma`-scaled branch.

## What it does

At every *refined* denoising step (chosen per-step by two editable schedules):

1. **Predict** — denoise the current latent at `sigma_i`.
2. **Perturb & re-denoise** — for `substeps` extra evaluations, rebuild the latent
   around the current prediction with partial noise mixing
   (`eps_mix = √(1−p²)·ε_cur + p·ε_rand`), full paper resampling (`p = 1`), or a
   Restart-style **sigma boost** (`p > 1`: denoise at `min(sigma_max, σ·p)`, then
   deterministically re-project back to `σ` along the ODE line).
3. **Uncertainty masking** — spatio-temporal regions whose prediction barely changed
   between substeps are considered *certain* and locked to their previous values
   (`l1_mean`, paper Eq. 10, or `l2_norm`); refinement stops early once
   `Certain Percentage` of all regions is certain.
4. **Step** — advance `sigma_i → sigma_i+1` from the refined `(x, denoised)` pair using
   the selected **Base Sampler**, reusing the already-computed refined prediction as the
   base sampler's first evaluation (**zero wasted NFEs**).

Contiguous *unrefined* spans are executed as a **single call** to the base sampler so
multistep solvers (DPM++ 2M / SDE, Res Multistep, ...) keep their full derivative history.

## Installation

Manual Installation:

   ```
   cd sd-webui-forge-classic/extensions
   git clone https://github.com/DevikinD/sd-webui-selfrefining-sampler-plus.git
   ```
Restart WebUI after installation. No extra dependencies are required (torch / tqdm / gradio only).

## Usage

1. In the **Sampler** section, select the new **`Self-Refine+`** sampling method
   (available in txt2img, img2img, and the Hires. fix sampler dropdowns).
2. Open the **Self-Refining Sampler+** accordion (below the sampler selection) and
   configure the schedules — settings only take effect while `Self-Refine+` is selected.
3. Generate. Enable **Verbose Logging** to see the per-step plan and uncertainty stats.

### Recommended starting point (Anima)

| Setting | Value |
| --- | --- |
| Steps | 24 – 32 |
| Base Sampler | `Euler` (or `DPM++ 2M`) |
| Substeps Preset | `Paper` (Max Substeps = 3) |
| Perturb Preset | `Full` (Strength Scale = 1.0) |
| Uncertainty Metric / Threshold | `l1_mean` / `0.25` |
| Certain Percentage | `0.999` |

Cost: total NFEs = `steps + Σ substeps` (the `Paper` curve refines roughly the first
third of the steps — expect ≈ 1.5–1.8× the runtime of plain Euler at 28 steps).
Reduce **Max Substeps** or narrow the substeps curve if it is too slow or too smooth.

## Parameters

| Parameter | Description |
| --- | --- |
| Max Substeps / Step | Maximum P&P evaluations per refined step (curve Y is a ratio of this). `0` disables refinement entirely. |
| Substeps Curve | JSON `[[x, y], ...]`, `x, y ∈ [0, 1]` — how many substeps run at each step (`y × Max Substeps`, rounded). Presets: `Paper`, `Early`, `Mid`, `Flat`, `Zero`. |
| Perturb Strength Scale | Maximum perturbation strength (curve Y is scaled by this). `0–1` = variance-preserving mixing at fixed σ; `1` = exact paper resampling; `>1` = Restart-style sigma boost. Presets: `Full`, `Decay`, `Bell`, `Ramp`, `Zero`. |
| Perturb Curve | JSON `[[x, y], ...]` — perturbation strength per step. |
| Uncertainty Metric | `l1_mean` (paper Eq. 10) or `l2_norm` (KJNodes style). |
| Uncertainty Threshold | Regions with a smaller inter-substep delta are locked; `0` disables masking. |
| Certain Percentage | Early-exit threshold for the fraction of certain regions. |
| Base Sampler | k-diffusion sampler used for stepping and unrefined spans (Euler, Euler a, Heun, LMS, LCM, DPM++ 2M / 2M SDE / SDE / 3M SDE / 2s a RF, Res Multistep, ER SDE). |
| P&P Seed | Seed for the perturbation noise; `-1` derives it from the generation seed (reproducible per seed + iteration). |
| Verbose Logging | Per-step schedule and uncertainty statistics in the console. |
| Apply in Hires. fix | Disable to refine only the first pass. |

Both curves are normalized over the *actual* sigma schedule of the current pass, so they
automatically adapt to txt2img / img2img / Hires. fix step counts (the runtime
equivalent of the node's `steps` X-axis grid). The **Preview Steps** slider only affects
the SVG preview. All settings are stored in the PNG infotext (`SRP *` keys) and restore
via the usual "Send to / paste" buttons.

## Differences from the ComfyUI version

- **No ComfyUI node graph** — the sampler is registered in the WebUI sampler dropdown
  and configured through an accordion script; the optional `SAMPLER` / `latent` inputs
  become the **Base Sampler** dropdown (curated list) and are otherwise not needed
  (Forge's Anima produces plain image latents, so the LTX2 flat audio/video split and
  `NestedTensor` support are not applicable and were dropped).
- **Curve editors** — the interactive lixma canvas editors are replaced by JSON
  control-point textboxes with the same presets and a live SVG preview; the runtime
  schedules are identical.
- The CFG denoiser's internal step counter is re-aligned to the true sampling step so
  prompt-editing schedules, *Skip Early CFG* and *NGMS* keep their usual meaning despite
  the extra evaluations.
- Live preview, interrupt, Refiner switching, inpaint masks, token merging and the
  Forge memory manager all keep working, since the sampler reuses the stock
  `CFGDenoiser` pipeline.

## Troubleshooting

- **Sampler missing from the dropdown** — check the console for `[SRP]` messages at
  startup; the extension requires the neo branch's `sd_samplers.add_sampler` API.
- **Results too smooth / waxy** — lower `Uncertainty Threshold` (e.g. `0.1`) or reduce
  the perturb curve in late steps (the `Decay` preset).
- **Too slow** — reduce `Max Substeps`, use the `Early`/`Mid` substeps presets, or
  disable refinement in Hires. fix.
- **OOM** — each substep is a full model evaluation; lower `Max Substeps` first.

## Attribution & Credits

- **Original node / algorithm implementation:**
  [ComfyUI-SelfRefiningSamplerPlus](https://github.com/Alex240z/ComfyUI-SelfRefiningSamplerPlus)
  by **Alex240z** — this extension is a direct port of its `sampler.py` logic, curve
  utilities, presets and default values.
- **Paper:** *Self-Refining Video Sampling* —
  [arXiv:2601.18577](https://arxiv.org/html/2601.18577v1) — all credit for the
  Predict-and-Perturb method and uncertainty masking goes to the paper's authors.
- [**KJNodes**](https://github.com/kijai/ComfyUI-KJNodes) — `SamplerSelfRefineVideo`,
  the upstream node's `l2_norm` metric and early-exit behaviour derive from it.
- **sd-webui-forge-classic (neo)** by [Haoming02](https://github.com/Haoming02), based on
  **stable-diffusion-webui-forge** by **lllyasviel**, based on
  **stable-diffusion-webui** by **AUTOMATIC1111** — sampler infrastructure, Forge
  `ModelPatcher`/`CFGDenoiser` pipeline and the built-in Spectrum extension that
  provided the extension patterns used here.
- **ComfyUI** by **comfyanonymous** — the vendored k-diffusion samplers
  (`modules_forge/packages/k_diffusion`) used as base samplers originate there.

Please consult the upstream repositories for their respective licenses; keep this
attribution block intact when redistributing.
