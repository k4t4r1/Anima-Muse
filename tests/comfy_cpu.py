# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional differential test. Run in a trusted CPU ComfyUI installation.
Only the test host uses Python. See docs/COMFY.md for the exact environment.
"""
import argparse
import ctypes as ct
import itertools
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("euler", "heun", "dpmpp_2m", "euler_ancestral", "dpmpp_2m_sde")
GRIDS = ("simple", "normal", "sgm_uniform", "karras", "exponential", "beta")
PTR = ct.POINTER(ct.c_float)
PREDICT = ct.CFUNCTYPE(ct.c_int, PTR, ct.c_float, PTR)


def sampler(lib, method, schedule, steps, shift):
    """Return a matched KSAMPLER and full sigma tensor for CPU text-to-image."""
    if not 1 <= steps <= 1000:
        raise ValueError("Expected 1 to 1000 steps")
    args = (method.encode(), schedule.encode(), steps, shift)
    types = [ct.c_char_p, ct.c_char_p, ct.c_int, ct.c_double]
    lib.anima_schedule.argtypes = types + [PTR, PTR]
    lib.anima_flow.argtypes = types + [ct.c_uint64, PTR, ct.c_int64, PREDICT]
    times = np.empty(steps + 1, dtype=np.float32)
    initial = ct.c_float()
    length = lib.anima_schedule(*args, times.ctypes.data_as(PTR), ct.byref(initial))
    if length <= 1:
        raise ValueError("Invalid schedule")
    times = times[:length]
    # Initial scaling precedes the solver's log-SNR correction.
    times[0] = initial.value
    grid = torch.from_numpy(times)

    def run(model, noise, sigmas, extra_args, callback=None, disable=True):
        if (noise.device.type != "cpu" or noise.dtype != torch.float32 or
                noise.size(0) != 1 or noise.numel() % 16 or
                extra_args.get("denoise_mask") is not None or not torch.equal(grid, sigmas)):
            raise ValueError("Expected full CPU FP32 schedule, one unmasked sample")
        x = noise.contiguous().clone()
        errors = []
        calls = 0

        @PREDICT
        def predict(src, t, dst):
            nonlocal calls
            try:
                # Native probe storage can expire immediately after this callback.
                a = torch.from_numpy(np.ctypeslib.as_array(src, (x.numel(),))).view_as(x).clone()
                sigma = torch.tensor([t], dtype=torch.float32)
                out = model(a, sigma, **extra_args)
                if out.shape != x.shape or out.dtype != torch.float32:
                    raise ValueError("Invalid x0 prediction")
                np.copyto(np.ctypeslib.as_array(dst, (x.numel(),)), out.reshape(-1).numpy())
                stride = 2 if method == "heun" else 1
                if callback and calls % stride == 0:
                    callback(dict(i=calls // stride, x=a, denoised=out,
                                  sigma=sigma[0], sigma_hat=sigma[0]))
                calls += 1
                return 1
            except BaseException as exc:
                errors.append(exc)
                return 0

        n = lib.anima_flow(*args, extra_args["seed"], x.numpy().ctypes.data_as(PTR),
                           x.numel(), predict)
        if errors:
            raise errors[0]
        if n != length - 1:
            raise RuntimeError("Native solver failed")
        return x

    return comfy.samplers.KSAMPLER(run), grid.clone()


def raw(x):
    return x.contiguous().numpy().tobytes()


def numeric(lib):
    from comfy import model_sampling as ms
    from comfy.k_diffusion import sampling as kd

    class Flow(ms.ModelSamplingDiscreteFlow, ms.CONST):
        pass

    flow = Flow()

    class Predictor:
        inner_model = SimpleNamespace(inner_model=SimpleNamespace(model_sampling=flow),
                                      model_patcher=SimpleNamespace(get_model_object=lambda _: flow))

        def __call__(self, x, sigma, **kwargs):
            return x - (x * .125 + .75 * sigma) * sigma

    for shift in (.0625, .5, 1., 1.7, 2.5, 3.):
        flow.set_parameters(shift=shift, multiplier=1.)
        for n in (1, 2, 3, 4, 5, 7, 8, 10, 12, 15, 16, 17, 20, 23, 24, 30, 32, 33,
                  40, 50, 64, 128, 250, 999, 1000):
            for name in GRIDS:
                _, grid = sampler(lib, "euler", name, n, shift)
                if raw(grid) != raw(comfy.samplers.calculate_sigmas(flow, name, n)):
                    raise AssertionError((shift, n, name))
    print("900 sigma arrays matched")
    for steps, count, seed, shift in (
            (1, 64, 2026, 3.), (2, 64, 1337, 3.), (3, 64, 424, .5), (8, 64, 1, .0625),
            (4, 3072, 2026, 3.), (8, 256, 123, 3.), (12, 256, 2**40 + 708, 2.5),
            (20, 64, 0, 1.7), (30, 64, 937, 3.), (50, 128, 4242, 1.), (8, 114688, 2026, 3.)):
        flow.set_parameters(shift=shift, multiplier=1.)
        for method, name in itertools.product(METHODS, GRIDS):
            native, grid = sampler(lib, method, name, steps, shift)
            ref = comfy.samplers.calculate_sigmas(flow, name, steps)
            x = comfy.sample.prepare_noise(torch.zeros(1, count), seed)
            traces = []
            for solve, sigmas in ((getattr(kd, "sample_" + method), ref),
                                  (native.sampler_function, grid)):
                trace = []

                def record(d):
                    trace.append((raw(d["x"]), raw(d["denoised"])))

                y = solve(Predictor(), x.clone(), sigmas, extra_args={"seed": seed},
                          callback=record, disable=True)
                traces.append((trace, raw(y)))
            if traces[0] != traces[1]:
                raise AssertionError((steps, count, method, name))
        print(f"{steps} steps, {count} elements: 30 trajectories matched")


def images(lib, args):
    from PIL import Image
    files = json.loads((ROOT / "muse.json").read_text())

    def path(name):
        return str(ROOT / "models" / files[name])

    clip = comfy.sd.load_clip(ckpt_paths=[path("text_encoder")])
    pos, neg = [clip.encode_from_tokens_scheduled(clip.tokenize(s)) for s in (args.prompt, "")]
    model = comfy.sd.load_diffusion_model(path("model"), model_options={"dtype": torch.bfloat16})
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(path("vae")), dtype=torch.bfloat16,
                       device=torch.device("cpu"))
    latent = comfy.sample.fix_empty_latent_channels(model, torch.zeros(1, 4, 16, 12))
    pairs = itertools.product(METHODS, GRIDS) if args.all else [(args.sampler, args.scheduler)]
    for method, name in pairs:
        noise = comfy.sample.prepare_noise(latent, args.seed)
        native, grid = sampler(lib, method, name, args.steps, 3.)
        options = dict(seed=args.seed, disable_pbar=True)
        result = comfy.sample.sample_custom(model, noise.clone(), 1., native, grid,
                                            pos, neg, latent, **options)

        def rgb(x):
            pixels = vae.decode(x).reshape(128, 96, 3).float().numpy()
            return np.clip(255. * pixels, 0, 255).astype(np.uint8)

        actual = rgb(result)
        ref = comfy.sample.sample(model, noise, args.steps, 1., method, name, pos, neg,
                                  latent, denoise=1., force_full_denoise=True, **options)
        same = raw(result) == raw(ref), actual.tobytes() == rgb(ref).tobytes()
        print(method, name, "latent", same[0], "RGB", same[1], flush=True)
        if not all(same):
            raise AssertionError("ComfyUI reference mismatch")
        if args.output:
            with args.output.open("xb") as f:
                Image.fromarray(actual).save(f, format="PNG")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--numeric", action="store_true")
    mode.add_argument("--all", action="store_true")
    parser.add_argument("--sampler", choices=METHODS, default="dpmpp_2m_sde")
    parser.add_argument("--scheduler", choices=GRIDS, default="karras")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--prompt", default="a white fox in the snow")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        if args.numeric or args.all:
            parser.error("--output requires a single image comparison")
        args.output = args.output.absolute()
    if not 0 <= args.seed < 2**64 - 1:
        parser.error("Invalid seed")
    if not (args.comfy / "comfy/samplers.py").is_file():
        parser.error("Supply the path to a complete ComfyUI source tree")
    sys.path.insert(0, str(args.comfy.resolve()))
    os.chdir(args.comfy)
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    sys.argv = ["test", "--cpu", "--bf16-unet", "--bf16-text-enc",
                "--bf16-vae", "--use-pytorch-cross-attention"]
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.sd, comfy.sample, comfy.samplers, comfy.utils
    import numpy as np
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    engine = ct.CDLL(str(ROOT / "bin/engine.so"))
    with torch.inference_mode():
        numeric(engine) if args.numeric else images(engine, args)
