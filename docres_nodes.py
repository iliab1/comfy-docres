"""
ComfyUI nodes for DocRes document image restoration.

Based on DocRes by ZZZHANG-jx et al.
  Paper : "DocRes: A Generalist Model Towards Unifying Document Image Restoration Tasks" (CVPR 2024)
  Repo  : https://github.com/ZZZHANG-jx/DocRes
  License: Apache-2.0

This wrapper adds ComfyUI node bindings and MPS / CPU device support.
"""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import cv2

# ── DocRes path ────────────────────────────────────────────────────────────────
# Default: clone DocRes next to this nodepack. Override with DOCRES_PATH env var.
_HERE = os.path.dirname(os.path.abspath(__file__))
DOCRES_PATH = os.environ.get(
    "DOCRES_PATH",
    os.path.join(os.path.dirname(_HERE), "DocRes"),
)

_DOCRES_UTILS = None

def _docres_utils():
    """Load DocRes utils.py by explicit path to avoid shadowing by ComfyUI's 'utils' package."""
    global _DOCRES_UTILS
    if _DOCRES_UTILS is not None:
        return _DOCRES_UTILS
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("_docres_utils", os.path.join(DOCRES_PATH, "utils.py"))
    assert _spec is not None and _spec.loader is not None, f"Cannot find DocRes utils at {DOCRES_PATH}"
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)  # type: ignore[union-attr]
    _DOCRES_UTILS = _mod
    return _DOCRES_UTILS


_DOCRES_REPO = "https://github.com/ZZZHANG-jx/DocRes.git"
_HF_WEIGHTS_REPO = "presencesw/DocRes"
_WEIGHTS = {
    "docres.pkl": os.path.join(DOCRES_PATH, "checkpoints", "docres.pkl"),
    "mbd.pkl":    os.path.join(DOCRES_PATH, "data", "MBD", "checkpoint", "mbd.pkl"),
}


def _ensure_docres():
    if os.path.isdir(DOCRES_PATH):
        return
    import subprocess
    print(f"[comfydocres] DocRes not found at {DOCRES_PATH}. Cloning...")
    result = subprocess.run(
        ["git", "clone", "--depth", "1", _DOCRES_REPO, DOCRES_PATH],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"[comfydocres] git clone failed:\n{result.stderr}")
    print(f"[comfydocres] DocRes cloned to {DOCRES_PATH}")


def _ensure_weights():
    missing = {name: path for name, path in _WEIGHTS.items() if not os.path.isfile(path)}
    if not missing:
        return
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise RuntimeError(
            "[comfydocres] huggingface_hub not installed. "
            "Run: pip install huggingface_hub"
        )
    for filename, dest in missing.items():
        print(f"[comfydocres] Downloading {filename} from {_HF_WEIGHTS_REPO}...")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        hf_hub_download(
            repo_id=_HF_WEIGHTS_REPO,
            filename=filename,
            local_dir=os.path.dirname(dest),
        )
        print(f"[comfydocres] Saved {filename} → {dest}")


_ensure_docres()
_ensure_weights()

if DOCRES_PATH not in sys.path:
    sys.path.insert(0, DOCRES_PATH)


# ── image conversion ───────────────────────────────────────────────────────────

def _to_cv2(t: torch.Tensor) -> np.ndarray:
    """ComfyUI [1,H,W,C] float32 RGB → OpenCV [H,W,C] uint8 BGR"""
    img = (t[0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def _to_comfy(img: np.ndarray) -> torch.Tensor:
    """OpenCV [H,W,C] uint8 BGR or [H,W] uint8 gray → ComfyUI [1,H,W,C] float32 RGB"""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)


# ── stride padding (mirrors DocRes stride_integral: pads TOP + LEFT) ───────────

def _stride_pad(img: np.ndarray, stride: int = 8):
    h, w = img.shape[:2]
    ph = (stride - h % stride) % stride
    pw = (stride - w % stride) % stride
    padded = cv2.copyMakeBorder(img, ph, 0, pw, 0, cv2.BORDER_REPLICATE)
    return padded, ph, pw


# ── prompt generators ──────────────────────────────────────────────────────────

def _prompt_deshadow(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    r = cv2.resize(img, (1024, 1024))
    bg_planes = []
    for plane in cv2.split(r):
        dilated = cv2.dilate(plane, np.ones((7, 7), np.uint8))
        bg_planes.append(cv2.medianBlur(dilated, 21))
    return cv2.resize(cv2.merge(bg_planes), (w, h))


def _prompt_appearance(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    r = cv2.resize(img, (1024, 1024))
    norm_planes = []
    for plane in cv2.split(r):
        dilated = cv2.dilate(plane, np.ones((7, 7), np.uint8))
        bg = cv2.medianBlur(dilated, 21)
        norm_planes.append(255 - cv2.absdiff(plane, bg))
    return cv2.resize(cv2.merge(norm_planes), (w, h))


def _prompt_deblur(img: np.ndarray) -> np.ndarray:
    ax = cv2.convertScaleAbs(cv2.Sobel(img, cv2.CV_16S, 1, 0))
    ay = cv2.convertScaleAbs(cv2.Sobel(img, cv2.CV_16S, 0, 1))
    hf = cv2.cvtColor(cv2.addWeighted(ax, 0.5, ay, 0.5, 0), cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(hf, cv2.COLOR_GRAY2BGR)


def _prompt_binarize(img: np.ndarray) -> np.ndarray:
    SauvolaModBinarization = _docres_utils().SauvolaModBinarization
    result, thresh = SauvolaModBinarization(img)
    thresh = thresh.astype(np.uint8)
    result = np.where(result > 155, 255, 0).astype(np.uint8)
    ax = cv2.convertScaleAbs(cv2.Sobel(img, cv2.CV_16S, 1, 0))
    ay = cv2.convertScaleAbs(cv2.Sobel(img, cv2.CV_16S, 0, 1))
    hf = cv2.cvtColor(cv2.addWeighted(ax, 0.5, ay, 0.5, 0), cv2.COLOR_BGR2GRAY)
    return np.stack([thresh, hf, result], axis=-1)


# ── inference helpers ──────────────────────────────────────────────────────────

_MAX_SIZE = 1600


def _autocast(device: torch.device):
    """float16 autocast on CUDA only; MPS and CPU run float32 (MPS float16 produces NaN)."""
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return torch.autocast(device_type="cpu", enabled=False)


def _to_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy((arr / 255.0).transpose(2, 0, 1)).unsqueeze(0).float().to(device)


def _run_restore(model, im_org: np.ndarray, prompt: np.ndarray, device: torch.device) -> np.ndarray:
    """Shared inference for deshadow/appearance/deblur: concat image+prompt, run model."""
    h, w = im_org.shape[:2]
    cat = np.concatenate((im_org, prompt), axis=-1)
    large = max(w, h) >= _MAX_SIZE
    ph = pw = 0
    if not large:
        cat, ph, pw = _stride_pad(cat, 8)
    else:
        cat = cv2.resize(cat, (_MAX_SIZE, _MAX_SIZE))
    with torch.no_grad(), _autocast(device):
        pred = torch.clamp(model(_to_tensor(cat, device)), 0, 1)
    pred = (pred[0].permute(1, 2, 0).cpu().float().numpy() * 255).astype(np.uint8)
    if not large:
        return pred[ph:, pw:]
    # large-image path: use model output as illumination map
    pred[pred == 0] = 1
    shadow_map = cv2.resize(im_org, (_MAX_SIZE, _MAX_SIZE)).astype(float) / pred.astype(float)
    shadow_map = cv2.resize(shadow_map, (w, h))
    shadow_map[shadow_map == 0] = 1e-5
    return np.clip(im_org.astype(float) / shadow_map, 0, 255).astype(np.uint8)


def _run_deblur(model, im_org: np.ndarray, device: torch.device):
    prompt = _prompt_deblur(im_org)
    cat, ph, pw = _stride_pad(np.concatenate((im_org, prompt), axis=-1), 8)
    with torch.no_grad(), _autocast(device):
        pred = torch.clamp(model(_to_tensor(cat, device)), 0, 1)
    pred = (pred[0].permute(1, 2, 0).cpu().float().numpy() * 255).astype(np.uint8)
    return prompt, pred[ph:, pw:]


def _run_binarize(model, im_org: np.ndarray, device: torch.device):
    prompt = _prompt_binarize(im_org)
    cat, ph, pw = _stride_pad(np.concatenate((im_org, prompt), axis=-1), 8)
    h_pad, w_pad = cat.shape[:2]
    with torch.no_grad(), _autocast(device):
        logits = model(_to_tensor(cat, device))[:, :2, :, :]
    pred = torch.max(torch.softmax(logits.float(), 1), 1)[1][0].cpu().numpy()
    pred = cv2.resize((pred * 255).astype(np.uint8), (w_pad, h_pad))
    return prompt, pred[ph:, pw:]


def _mbd_predict_mask(img_bgr: np.ndarray, mbd_pkl: str, device: torch.device) -> np.ndarray:
    """Device-aware reimplementation of net1_net2_infer_single_im (original is CUDA-only)."""
    _mbd_path = os.path.join(DOCRES_PATH, "data", "MBD")
    if _mbd_path not in sys.path:
        sys.path.insert(0, _mbd_path)
    from model.deep_lab_model.deeplab import DeepLab

    seg = DeepLab(num_classes=1, backbone="resnet", output_stride=16, sync_bn=None, freeze_bn=False)
    checkpoint = torch.load(mbd_pkl, map_location=device, weights_only=False)
    state = _docres_utils().convert_state_dict(checkpoint["model_state"])
    seg.load_state_dict(state)
    seg.eval().to(device)

    h, w = img_bgr.shape[:2]
    inp = cv2.GaussianBlur(cv2.resize(img_bgr, (448, 448)), (15, 15), 0)
    inp = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    inp = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0).float().to(device)

    with torch.no_grad():
        pred = seg(inp)
    mask = F.interpolate(pred[:, 0:1], (h, w)).squeeze().cpu().numpy()
    mask = (mask * 255).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=3)
    mask = cv2.erode(mask, kernel, iterations=3)
    mask[mask > 100] = 255
    mask[mask <= 100] = 0
    return mask


def _run_dewarp(model, im_org: np.ndarray, mbd_pkl: str, device: torch.device):
    getBasecoord = _docres_utils().getBasecoord

    INPUT_SIZE = 256
    im_copy = im_org.copy()
    mask = _mbd_predict_mask(im_copy, mbd_pkl, device)
    base_coord = getBasecoord(INPUT_SIZE, INPUT_SIZE) / INPUT_SIZE
    im_copy[mask == 0] = 0
    mask_r = cv2.resize(mask, (INPUT_SIZE, INPUT_SIZE)) / 255.0
    prompt_arr = np.concatenate((base_coord, np.expand_dims(mask_r, -1)), axis=-1)

    h, w = im_copy.shape[:2]
    im_in = cv2.resize(im_copy, (INPUT_SIZE, INPUT_SIZE)) / 255.0
    im_t = torch.from_numpy(im_in.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
    pr_t = torch.from_numpy(prompt_arr.transpose(2, 0, 1)).unsqueeze(0).float().to(device)

    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        pred = model(torch.cat((im_t, pr_t), dim=1))[0][:2].permute(1, 2, 0).cpu().numpy()

    pred = pred + base_coord
    for _ in range(15):
        pred = cv2.blur(pred, (3, 3), borderType=cv2.BORDER_REPLICATE)
    pred = cv2.resize(pred, (w, h)) * np.array([w, h], dtype=np.float32)
    out = cv2.remap(im_org, pred[:, :, 0].astype(np.float32), pred[:, :, 1].astype(np.float32), cv2.INTER_LINEAR)

    prompt_vis = (prompt_arr * 255).clip(0, 255).astype(np.uint8)
    prompt_vis = cv2.resize(prompt_vis, (w, h))
    return prompt_vis, out


# ── nodes ──────────────────────────────────────────────────────────────────────

class DocResLoadModel:
    """Load DocRes model weights. Required input for all DocRes nodes."""

    @classmethod
    def INPUT_TYPES(cls):
        default_docres = os.path.join(DOCRES_PATH, "checkpoints", "docres.pkl")
        default_mbd = os.path.join(DOCRES_PATH, "data", "MBD", "checkpoint", "mbd.pkl")
        return {
            "required": {
                "model_path": ("STRING", {
                    "default": default_docres,
                    "tooltip": "Path to docres.pkl — downloaded automatically if missing.",
                }),
            },
            "optional": {
                "dewarp_model_path": ("STRING", {
                    "default": default_mbd,
                    "tooltip": "Path to mbd.pkl — required only for Dewarping and End2End nodes.",
                }),
            },
        }

    RETURN_TYPES = ("DOCRES_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = "DocRes"

    def load(self, model_path: str, dewarp_model_path: str = ""):
        if DOCRES_PATH not in sys.path:
            sys.path.insert(0, DOCRES_PATH)
        from models import restormer_arch
        convert_state_dict = _docres_utils().convert_state_dict

        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

        model = restormer_arch.Restormer(
            inp_channels=6, out_channels=3, dim=48,
            num_blocks=[2, 3, 3, 4], num_refinement_blocks=4,
            heads=[1, 2, 4, 8], ffn_expansion_factor=2.66,
            bias=False, LayerNorm_type="WithBias", dual_pixel_task=True,
        )
        map_loc = "cpu" if device.type == "cpu" else str(device)
        state = convert_state_dict(torch.load(model_path, map_location=map_loc, weights_only=False)["model_state"])
        model.load_state_dict(state)
        model.eval().to(device)

        return ({"model": model, "device": device, "mbd_pkl": os.path.abspath(dewarp_model_path) if dewarp_model_path else ""},)


class DocResDeshadowing:
    """Remove shadows from document images."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": ("DOCRES_MODEL",),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("restored", "prompt_vis")
    FUNCTION = "run"
    CATEGORY = "DocRes"

    def run(self, image: torch.Tensor, model: dict):
        im = _to_cv2(image)
        prompt = _prompt_deshadow(im)
        out = _run_restore(model["model"], im, prompt, model["device"])
        return (_to_comfy(out), _to_comfy(prompt))


class DocResAppearance:
    """Enhance document appearance (uneven lighting, color casts)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": ("DOCRES_MODEL",),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("restored", "prompt_vis")
    FUNCTION = "run"
    CATEGORY = "DocRes"

    def run(self, image: torch.Tensor, model: dict):
        im = _to_cv2(image)
        prompt = _prompt_appearance(im)
        out = _run_restore(model["model"], im, prompt, model["device"])
        return (_to_comfy(out), _to_comfy(prompt))


class DocResDeblurring:
    """Deblur document images."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": ("DOCRES_MODEL",),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("restored", "prompt_vis")
    FUNCTION = "run"
    CATEGORY = "DocRes"

    def run(self, image: torch.Tensor, model: dict):
        im = _to_cv2(image)
        prompt, out = _run_deblur(model["model"], im, model["device"])
        return (_to_comfy(out), _to_comfy(prompt))


class DocResBinarization:
    """Binarize document images (black & white)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": ("DOCRES_MODEL",),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("restored", "prompt_vis")
    FUNCTION = "run"
    CATEGORY = "DocRes"

    def run(self, image: torch.Tensor, model: dict):
        im = _to_cv2(image)
        prompt, out = _run_binarize(model["model"], im, model["device"])
        return (_to_comfy(out), _to_comfy(prompt))


class DocResDewarping:
    """Dewarp curved/folded document pages. Requires mbd_pkl loaded in DocResLoadModel."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": ("DOCRES_MODEL",),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("restored", "prompt_vis")
    FUNCTION = "run"
    CATEGORY = "DocRes"

    def run(self, image: torch.Tensor, model: dict):
        mbd_pkl = model.get("mbd_pkl", "")
        if not mbd_pkl or not os.path.isfile(mbd_pkl):
            raise ValueError(f"DocResDewarping requires mbd_pkl. Got: '{mbd_pkl}'")
        im = _to_cv2(image)
        prompt_vis, out = _run_dewarp(model["model"], im, mbd_pkl, model["device"])
        return (_to_comfy(out), _to_comfy(prompt_vis))


class DocResEnd2End:
    """Full pipeline: dewarping → deshadowing → appearance. Requires mbd_pkl."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": ("DOCRES_MODEL",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("restored",)
    FUNCTION = "run"
    CATEGORY = "DocRes"

    def run(self, image: torch.Tensor, model: dict):
        mbd_pkl = model.get("mbd_pkl", "")
        if not mbd_pkl or not os.path.isfile(mbd_pkl):
            raise ValueError(f"DocResEnd2End requires mbd_pkl. Got: '{mbd_pkl}'")
        m = model["model"]
        device = model["device"]
        im = _to_cv2(image)
        _, im = _run_dewarp(m, im, mbd_pkl, device)
        im = _run_restore(m, im, _prompt_deshadow(im), device)
        im = _run_restore(m, im, _prompt_appearance(im), device)
        return (_to_comfy(im),)


# ── registrations ──────────────────────────────────────────────────────────────

NODE_CLASS_MAPPINGS = {
    "DocResLoadModel": DocResLoadModel,
    "DocResDeshadowing": DocResDeshadowing,
    "DocResAppearance": DocResAppearance,
    "DocResDeblurring": DocResDeblurring,
    "DocResBinarization": DocResBinarization,
    "DocResDewarping": DocResDewarping,
    "DocResEnd2End": DocResEnd2End,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DocResLoadModel": "Load DocRes Model",
    "DocResDeshadowing": "DocRes Deshadowing",
    "DocResAppearance": "DocRes Appearance",
    "DocResDeblurring": "DocRes Deblurring",
    "DocResBinarization": "DocRes Binarization",
    "DocResDewarping": "DocRes Dewarping",
    "DocResEnd2End": "DocRes End2End",
}
