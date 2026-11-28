"""Forge sampler wiring: registers 'Self-Refine+' into the webui sampler list."""

import torch

from modules import sd_samplers_common
from modules.sd_samplers_kdiffusion import KDiffusionSampler
from modules.shared import opts
from modules.script_callbacks import ExtraNoiseParams, extra_noise_callback
from backend.sampling.sampling_function import sampling_cleanup, sampling_prepare

try:
    import k_diffusion.external  # noqa: F401  (same top-level package the core samplers use)
    import k_diffusion.sampling as k_sampling
except Exception:  # pragma: no cover
    from modules_forge.packages.k_diffusion import sampling as k_sampling

from .refine import srp_sample
from .settings import SrpSettings

SAMPLER_NAME = "Self-Refine+"
SAMPLER_ALIASES = ["self_refine_plus", "selfrefine", "srp"]

# name -> (k-diffusion function, extra kwargs it accepts)
BASE_SAMPLERS = {
    "Euler": (k_sampling.sample_euler, ()),
    "Euler a": (k_sampling.sample_euler_ancestral, ("eta", "s_noise")),
    "Heun": (k_sampling.sample_heun, ("s_churn", "s_tmin", "s_tmax", "s_noise")),
    "LMS": (k_sampling.sample_lms, ()),
    "LCM": (k_sampling.sample_lcm, ()),
    "DPM++ 2M": (k_sampling.sample_dpmpp_2m, ()),
    "DPM++ 2M SDE": (k_sampling.sample_dpmpp_2m_sde, ("eta", "s_noise", "noise_sampler")),
    "DPM++ SDE": (k_sampling.sample_dpmpp_sde, ("eta", "s_noise", "noise_sampler")),
    "DPM++ 3M SDE": (k_sampling.sample_dpmpp_3m_sde, ("eta", "s_noise", "noise_sampler")),
    "DPM++ 2s a RF": (k_sampling.sample_dpmpp_2s_ancestral, ("eta", "s_noise")),
    "Res Multistep": (k_sampling.sample_res_multistep, ("s_noise", "noise_sampler")),
    "ER SDE": (k_sampling.sample_er_sde, ("s_noise", "noise_sampler")),
}

BASE_SAMPLER_CHOICES = list(BASE_SAMPLERS.keys())


class SelfRefiningSampler(KDiffusionSampler):
    """K-Diffusion sampler running Predict-and-Perturb self-refinement (arXiv:2601.18577)."""

    def __init__(self, sd_model, options=None):
        # funcname is only a placeholder; self.func is never invoked.
        super().__init__("sample_euler", sd_model, options)

    # ------------------------------------------------------------------ utils

    def _build_base(self, p, name, x, sigmas):
        """Build the base-sampler callable + kwargs for one pass (eta/noise etc.)."""
        func, param_names = BASE_SAMPLERS.get(name, BASE_SAMPLERS["Euler"])
        kwargs = {}
        for param in param_names:
            if param == "noise_sampler":
                kwargs[param] = self.create_noise_sampler(x, sigmas, p)
            elif param == "eta":
                kwargs[param] = p.eta if p.eta is not None else getattr(opts, self.eta_option_field, self.eta_default)
            elif param == "s_tmax":
                kwargs[param] = getattr(opts, param, getattr(p, param, 0.0)) or self.s_tmax
            else:
                kwargs[param] = getattr(opts, param, getattr(p, param, None))
        return func, kwargs

    def _run_loop(self, x, sigmas, p):
        settings = getattr(p, "srp_settings", None)
        if not isinstance(settings, SrpSettings):
            settings = SrpSettings()

        base_name = settings.base_sampler if settings.base_sampler in BASE_SAMPLERS else "Euler"
        base_func, base_kwargs = self._build_base(p, base_name, x, sigmas)

        seed = settings.seed
        if seed is None or int(seed) < 0:
            seed = int(p.all_seeds[0]) + 7919 * int(getattr(p, "iteration", 0) or 0)

        return srp_sample(
            self.model_wrap_cfg,
            x,
            sigmas,
            extra_args=self.sampler_extra_args,
            callback=self.callback_state,
            disable=False,
            settings=settings,
            base_func=base_func,
            base_kwargs=base_kwargs,
            base_name=base_name,
            predictor=self.model_wrap.predictor,
            cfg_denoiser=self.model_wrap_cfg,
            seed=int(seed),
        )

    # ------------------------------------------------------------------ txt2img

    def sample(self, p, x, conditioning, unconditional_conditioning, steps=None, image_conditioning=None):
        unet_patcher = self.model_wrap.inner_model.forge_objects.unet
        sampling_prepare(unet_patcher, x=x)

        steps = steps or p.steps

        sigmas = self.get_sigmas(p, steps).to(x.device)

        if opts.sgm_noise_multiplier:
            p.extra_generation_params["SGM noise multiplier"] = True

        x = self.model_wrap.predictor.noise_scaling(sigmas[0], x, torch.zeros_like(x), max_denoise=opts.sgm_noise_multiplier)

        self.initialize(p)

        self.sampler_extra_args = {
            "cond": conditioning,
            "image_cond": image_conditioning,
            "uncond": unconditional_conditioning,
            "cond_scale": p.cfg_scale,
            "s_min_uncond": self.s_min_uncond,
        }

        p.sd_model.forge_objects.unet.model_options["transformer_options"]["sampling_sigmas"] = sigmas

        samples = self.launch_sampling(steps, lambda: self._run_loop(x, sigmas, p))

        self.add_infotext(p)

        sampling_cleanup(unet_patcher)

        return samples

    # ------------------------------------------------------------------ img2img

    def sample_img2img(self, p, x, noise, conditioning, unconditional_conditioning, steps=None, image_conditioning=None):
        unet_patcher = self.model_wrap.inner_model.forge_objects.unet
        sampling_prepare(unet_patcher, x=x)

        steps, t_enc = sd_samplers_common.setup_img2img_steps(p, steps)

        sigmas = self.get_sigmas(p, steps).to(x.device)
        sigma_sched = sigmas[steps - t_enc - 1 :]

        x = x.to(noise)

        xi = self.model_wrap.predictor.noise_scaling(sigma_sched[0], noise, x, max_denoise=False)

        if opts.img2img_extra_noise > 0:
            p.extra_generation_params["Extra noise"] = opts.img2img_extra_noise
            extra_noise_params = ExtraNoiseParams(noise, x, xi)
            extra_noise_callback(extra_noise_params)
            noise = extra_noise_params.noise
            xi += noise * opts.img2img_extra_noise

        self.initialize(p)

        self.model_wrap_cfg.init_latent = x

        self.sampler_extra_args = {
            "cond": conditioning,
            "image_cond": image_conditioning,
            "uncond": unconditional_conditioning,
            "cond_scale": p.cfg_scale,
            "s_min_uncond": self.s_min_uncond,
        }

        p.sd_model.forge_objects.unet.model_options["transformer_options"]["sampling_sigmas"] = sigmas

        samples = self.launch_sampling(t_enc + 1, lambda: self._run_loop(xi, sigma_sched, p))

        self.add_infotext(p)

        sampling_cleanup(unet_patcher)

        return samples


def register_sampler() -> bool:
    """Register the 'Self-Refine+' sampler (idempotent; survives Reload UI)."""
    try:
        from modules import sd_samplers

        if any(x.name == SAMPLER_NAME for x in sd_samplers.all_samplers):
            return True

        if not hasattr(sd_samplers, "add_sampler"):
            print(f"[SRP] `sd_samplers.add_sampler` not available; {SAMPLER_NAME} not registered")
            return False

        sd_samplers.add_sampler(
            sd_samplers_common.SamplerData(
                SAMPLER_NAME,
                lambda model: SelfRefiningSampler(model),
                list(SAMPLER_ALIASES),
                {},
            )
        )
        print(f"[SRP] Registered sampler: {SAMPLER_NAME}")
        return True
    except Exception as e:
        print(f"[SRP] Failed to register sampler: {type(e).__name__}: {e}")
        return False
