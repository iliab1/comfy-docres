# ComfyUI DocRes

ComfyUI custom nodes for [DocRes](https://github.com/ZZZHANG-jx/DocRes) — a unified document image restoration model covering deshadowing, appearance enhancement, deblurring, binarization, and dewarping.

## Nodes

| Node | Description |
|------|-------------|
| **Load DocRes Model** | Load weights. Required input for all other nodes. |
| **DocRes Deshadowing** | Remove shadows from document images. |
| **DocRes Appearance** | Fix uneven lighting and colour casts. |
| **DocRes Deblurring** | Deblur document images. |
| **DocRes Binarization** | Convert to black & white. |
| **DocRes Dewarping** | Unwarp curved/folded pages. Requires `dewarp_model_path`. |
| **DocRes End2End** | Full pipeline: dewarp → deshadow → appearance. |

All nodes return a `restored` image and a `prompt_vis` debug visualisation.

## Installation

### Via ComfyUI Manager

Search for **ComfyUI DocRes** and install.

### Manual

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/iliab1/comfydocres.git comfy-docres
pip install -r comfy-docres/requirements.txt
```

The DocRes model repo and weights are downloaded automatically on first use.  
Set the `DOCRES_PATH` environment variable to point to an existing DocRes checkout instead.

## Notes

- **CUDA (Windows / Linux):** inference runs float16 — same as original DocRes.
- **MPS (Apple Silicon):** runs float32 to avoid NaN outputs from float16.
- **CPU:** runs float32.
- **Dewarping** outputs the same H×W as the input — designed for book pages, not narrow receipts.
- The `DocRes` folder in `custom_nodes` may show an `IMPORT FAILED` warning in the log — harmless, it is the upstream model repo not a node.

## Credits

- Original paper and model: [DocRes (CVPR 2024)](https://github.com/ZZZHANG-jx/DocRes)
- Weights hosted by [presencesw/DocRes](https://huggingface.co/presencesw/DocRes) on Hugging Face

## License

GNU General Public License v3
