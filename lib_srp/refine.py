"""Predict-and-Perturb self-refinement loop.

Port of the upstream `sample_selfrefine_plus` (ComfyUI-SelfRefiningSamplerPlus,
arXiv:2601.18577). In Forge — exactly like ComfyUI — the `model` callable is the
CFG-wrapped denoiser: `model(x, sigma) -> CFG-denoised`, one row per image.
"""

import math

import torch
from tqdm.auto import tqdm

from .curves import evaluate_schedule
from .settings import SrpSettings


def to_d(x, sigma, denoised):
    """Karras ODE derivative: (x - denoised) / sigma"""
    return (x - denoised) / sigma


def _compute_uncertainty(diff, metric):
    if metric == "l2_norm":
        return torch.sqrt(torch.sum(diff ** 2, dim=1)) / diff.shape[1]
    # Paper Eq. (10): channel-averaged L1 norm
    return diff.abs().mean(dim=1)


def _perturb_tensor(x_cur, denoised, sigma, noise, strength, is_const, sigma_eff=None):
    """Perturbation operator supporting partial (0..1) and sigma-boosted (>1) strengths.

    - strength == 0.0: identity (x_cur).
    - 0 < strength < 1: variance-preserving noise mixing at fixed sigma:
        eps_mix = sqrt(1 - p^2) * eps_cur + p * noise
    - strength == 1.0: exact paper Perturb at sigma:
        (1 - sigma) * denoised + sigma * noise (CONST / flow matching, e.g. Anima)
        or denoised + sigma * noise (EPS / EDM).
    - strength > 1.0: Restart-style sigma boost to sigma_eff = min(sigma_max, sigma * strength)
        with full fresh unit-variance noise at sigma_eff.
    """
    target_sigma = sigma_eff if sigma_eff is not None else sigma
    if strength >= 1.0 - 1e-6:
        if is_const:
            return (1.0 - target_sigma) * denoised + target_sigma * noise
        return denoised + target_sigma * noise

    if strength <= 1e-6 or float(sigma) <= 1e-8:
        return x_cur

    keep = math.sqrt(max(0.0, 1.0 - strength * strength))
    if is_const:
        eps_cur = (x_cur - (1.0 - sigma) * denoised) / sigma
        eps_mix = keep * eps_cur + strength * noise
        return (1.0 - sigma) * denoised + sigma * eps_mix
    eps_cur = (x_cur - denoised) / sigma
    eps_mix = keep * eps_cur + strength * noise
    return denoised + sigma * eps_mix


def _perturb_state(x_cur, denoised, sigma, generator, strength, is_const, sigma_eff=None):
    # CPU generator => deterministic across devices / batch layouts (same as upstream)
    noise = torch.randn(x_cur.shape, device="cpu", generator=generator).to(x_cur)
    return _perturb_tensor(x_cur, denoised, sigma, noise, strength, is_const, sigma_eff=sigma_eff)


def _reproject_to_sigma(x_boost, denoised, sigma_eff, sigma):
    """Deterministically project a boosted-sigma state back to sigma along the ODE line."""
    return x_boost + (sigma - sigma_eff) * to_d(x_boost, sigma_eff, denoised)


class _CachedFirstEvalModel:
    """Wraps the CFG denoiser so one already-computed denoised prediction is reused.

    When advancing sigma_i -> sigma_{i+1} with the base sampler right after P&P
    refinement, the base sampler's first model call at (x_refined, sigma_i) hits
    this cache and avoids a wasted NFE. Attribute lookups (inner_model, predictor,
    ...) are transparently forwarded.
    """

    def __init__(self, model, cached_x, cached_sigma, cached_denoised):
        self._model = model
        self._cached_x = cached_x
        self._cached_sigma = float(cached_sigma)
        self._cached_denoised = cached_denoised
        self._used = False

    def __getattr__(self, name):
        return getattr(self._model, name)

    def __call__(self, x, sigma, **kwargs):
        if not self._used and x is self._cached_x:
            try:
                sigma_val = float(sigma[0]) if sigma.ndim > 0 else float(sigma)
            except Exception:
                sigma_val = None
            if sigma_val is not None and math.isclose(sigma_val, self._cached_sigma, rel_tol=1e-5, abs_tol=1e-7):
                self._used = True
                return self._cached_denoised
        self._used = True
        return self._model(x, sigma, **kwargs)


def _predictor_info(predictor, sigma0):
    """Detect flow matching (CONST) vs standard diffusion (EPS/V/EDM) noise scaling.

    Anima uses Forge's `PredictionDiscreteFlow` (prediction_type == "const",
    sigma_max == 1.0), so the exact flow-matching perturbation branch is used.
    """
    if predictor is not None and getattr(predictor, "prediction_type", None) is not None:
        is_const = predictor.prediction_type == "const"
    else:
        is_const = sigma0 <= 1.0 + 1e-4
    try:
        sigma_max = float(predictor.sigma_max)
    except Exception:
        sigma_max = 1.0 if is_const else 14.6146
    return is_const, sigma_max


def srp_sample(
    model,
    x,
    sigmas,
    *,
    extra_args=None,
    callback=None,
    disable=None,
    settings=None,
    base_func=None,
    base_kwargs=None,
    base_name="Euler",
    predictor=None,
    cfg_denoiser=None,
    seed=None,
):
    settings = settings or SrpSettings()
    extra_args = {} if extra_args is None else extra_args
    base_kwargs = {} if base_kwargs is None else base_kwargs

    total_steps = len(sigmas) - 1
    if total_steps <= 0:
        return x

    if not settings.enabled:
        substeps_plan = [0] * total_steps
        perturb_plan = [0.0] * total_steps
    else:
        substeps_plan = evaluate_schedule(settings.substeps_curve, total_steps, scale=max(0, int(settings.max_substeps)), as_int=True, default_val=0.0)
        perturb_plan = evaluate_schedule(settings.perturb_curve, total_steps, scale=float(settings.perturb_strength_scale), as_int=False, default_val=1.0)

    is_const, sigma_max = _predictor_info(predictor, float(sigmas[0]))

    if settings.verbose:
        tqdm.write(f"[SRP] steps={total_steps} base={base_name} flow_matching={is_const} sigma_max={sigma_max:.4f}")
        for idx in range(total_steps):
            if substeps_plan[idx] > 0 and perturb_plan[idx] > 1e-6:
                tqdm.write(f"[SRP]   step {idx:2d} (sigma={float(sigmas[idx]):.4f}): substeps={substeps_plan[idx]}, perturb={perturb_plan[idx]:.3f}")

    def _is_refined(idx):
        return substeps_plan[idx] > 0 and perturb_plan[idx] > 1e-6 and float(sigmas[idx]) > 1e-8

    def _align(step):
        # Keep the CFGDenoiser step counter aligned with the real sampling step so
        # prompt-edit schedules / Skip Early CFG / NGMS stay correct despite the
        # extra P&P evaluations.
        if cfg_denoiser is not None:
            try:
                cfg_denoiser.step = int(step)
            except Exception:
                pass

    sigma_in = x.new_ones([x.shape[0]])

    generator = torch.Generator(torch.device("cpu"))
    if seed is not None:
        generator = generator.manual_seed(int(seed))

    pbar = tqdm(total=total_steps, disable=disable, desc="Self-Refine+")

    try:
        i = 0
        while i < total_steps:
            sigma, sigma_next = sigmas[i], sigmas[i + 1]

            # --- Fast path: contiguous unrefined span as ONE base-sampler call ---
            # Preserves multistep derivative history (dpmpp_2m, dpmpp_sde, res_multistep, ...).
            if not _is_refined(i) and base_func is not None:
                span_end = i + 1
                while span_end < total_steps and not _is_refined(span_end):
                    span_end += 1

                pbar.set_description(f"Self-Refine+ (base {i}-{span_end - 1}/{total_steps})")

                if callback is not None:
                    def _span_callback(info, _offset=i):
                        remapped = dict(info)
                        remapped["i"] = info["i"] + _offset
                        callback(remapped)
                else:
                    _span_callback = None

                x = base_func(model, x, sigmas[i : span_end + 1].clone(), extra_args=extra_args, callback=_span_callback, disable=True, **base_kwargs)

                pbar.update(span_end - i)
                i = span_end
                continue

            _align(i)

            if not _is_refined(i):
                # --- plain Euler step (no refinement) ---
                pbar.set_description("Self-Refine+")
                denoised = model(x, sigma * sigma_in, **extra_args)
                if callback is not None:
                    callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": denoised})
                if float(sigma_next) == 0.0:
                    x = denoised
                else:
                    x = x + (sigma_next - sigma) * to_d(x, sigma, denoised)
                _align(i + 1)
                pbar.update(1)
                i += 1
                continue

            # --- Predict-and-Perturb (P&P) refinement at sigma (or boosted sigma_eff when p > 1) ---
            num_substeps = int(substeps_plan[i])
            p_strength = float(perturb_plan[i])

            if settings.verbose:
                tqdm.write(f"[SRP] step {i:3d} (sigma={float(sigma):.4f}): substeps={num_substeps}, perturb={p_strength:.3f}")

            m = num_substeps + 1
            prev_certain_mask = None
            prev_denoised = None
            prev_x_in = None
            is_certain = False

            sigma_f = float(sigma)
            if p_strength > 1.0 + 1e-6:
                cap = min(sigma_max, 0.999) if is_const else sigma_max
                sigma_eff_val = max(sigma_f, min(cap, sigma_f * p_strength))
                sigma_eff = sigma.new_tensor(sigma_eff_val)
            else:
                sigma_eff = sigma
            use_boost = float(sigma_eff) > sigma_f + 1e-6

            for ii in range(m):
                pbar.set_description(f"Self-Refine+ {i}/{total_steps} (sub {ii + 1}/{m}, p={p_strength:.2f})")
                if is_certain:
                    break

                if ii == 0:
                    x_model_in = x
                    eval_sigma = sigma
                else:
                    eval_sigma = sigma_eff if use_boost else sigma
                    x_model_in = _perturb_state(prev_x_in, prev_denoised, sigma, generator, p_strength, is_const, sigma_eff=eval_sigma)

                _align(i)
                denoised = model(x_model_in, eval_sigma * sigma_in, **extra_args)

                # Re-project boosted states back to sigma so x_in lives at the exact
                # noise level for masking and for the base-sampler stepping.
                if ii > 0 and use_boost:
                    x_in = _reproject_to_sigma(x_model_in, denoised, eval_sigma, sigma)
                else:
                    x_in = x_model_in

                if prev_denoised is not None and settings.uncertainty_threshold > 0.0:
                    diff = denoised - prev_denoised
                    uncertainty = _compute_uncertainty(diff, settings.uncertainty_metric)
                    certain_mask = uncertainty < settings.uncertainty_threshold

                    if prev_certain_mask is not None:
                        certain_mask = certain_mask | prev_certain_mask

                    certain_ratio = float(certain_mask.sum()) / max(1, certain_mask.numel())
                    if settings.verbose:
                        tqdm.write(f"[SRP]   sub {ii + 1}/{m}: unc=[{float(uncertainty.min()):.4f}, {float(uncertainty.max()):.4f}], certain={certain_ratio:.4f}")

                    if certain_ratio > settings.certain_percentage:
                        is_certain = True

                    mask_f = certain_mask.to(dtype=denoised.dtype).unsqueeze(1)
                    x_in = mask_f * prev_x_in + (1.0 - mask_f) * x_in
                    denoised = mask_f * prev_denoised + (1.0 - mask_f) * denoised

                    prev_certain_mask = certain_mask

                prev_denoised = denoised
                prev_x_in = x_in

            # --- Advance sigma_i -> sigma_{i+1} from the refined state ---
            if float(sigma_next) == 0.0:
                x = prev_denoised
            elif base_func is None:
                x = prev_x_in + (sigma_next - sigma) * to_d(prev_x_in, sigma, prev_denoised)
            else:
                cached_model = _CachedFirstEvalModel(model, prev_x_in, sigma_f, prev_denoised)
                _align(i)
                x = base_func(cached_model, prev_x_in, sigmas[i : i + 2].clone(), extra_args=extra_args, callback=None, disable=True, **base_kwargs)

            if callback is not None:
                callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": float(sigma_eff), "denoised": prev_denoised})

            _align(i + 1)
            pbar.update(1)
            i += 1
    finally:
        pbar.close()

    return x
