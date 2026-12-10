# Vendored upstream: rule-guided-music (Huang et al., ICML 2024)

- Source: https://github.com/yjhuangcd/rule-guided-music
- Pinned commit: `8ab4fa72aad202af16c3ddf676615e52d3d85c63` (master HEAD on 2026-12-10)
- Files are copied **byte-for-byte** from that commit, keeping upstream paths.
  The only modified file is `taming/models/klvae_pedal.py`; its patch is listed
  below and committed separately so `git log -p` shows it in isolation.
- Only the files this project reads are vendored; nothing else from upstream is used.

## Licenses

| Vendored path | Origin | License |
|---|---|---|
| everything (repo-level) | yjhuangcd/rule-guided-music | MIT, `LICENSE` |
| `guided_diffusion/dit.py` | facebookresearch/DiT (Meta header retained) | **CC BY-NC 4.0**, `THIRD_PARTY_LICENSES/DiT-LICENSE.txt` |
| `taming/**` | CompVis/taming-transformers, latent-diffusion (`AutoencoderKL`) | MIT, `THIRD_PARTY_LICENSES/taming-transformers-LICENSE`, `latent-diffusion-LICENSE` |
| `guided_diffusion/respace.py`, `train_util.py` | openai/guided-diffusion | MIT, `THIRD_PARTY_LICENSES/guided-diffusion-LICENSE` |
| `pretty_midi/**` | craffel/pretty-midi 0.2.10, modified by Huang (onset roll) | MIT, `THIRD_PARTY_LICENSES/pretty-midi-LICENSE.txt` |

The DiT code is non-commercial (CC BY-NC 4.0); this is a course project.

## How the files are used (`diffusion/upstream.py`)

`diffusion/upstream.py` puts this directory on `sys.path` (only inside the
diffusion environment), so upstream absolute imports (`taming.…`, `pretty_midi`)
resolve here. It asserts that `pretty_midi` is this fork, never the stock package.

| Upstream symbol | Use |
|---|---|
| `guided_diffusion/dit.py: DiTRotary` | imported directly (needs timm 0.9.2, rotary-embedding-torch 0.3.2) |
| `taming/models/klvae_pedal.py: AutoencoderKL` | imported directly after the patch below |
| `taming/modules/...: Encoder, Decoder, DiagonalGaussianDistribution` | imported by `AutoencoderKL` |
| `taming-transformers/configs/pr/kl/f8-all-onset.yaml` | VAE architecture config |
| `datasets/piano_roll_all.py: quantize_pedal, get_full_piano_roll` | **extracted by name** (see below) |
| `guided_diffusion/midi_util.py: decode_sample_for_midi, save_piano_roll_midi` | extracted by name |
| `music_rule_guidance/piano_roll_to_chord.py: piano_roll_to_pretty_midi` | extracted by name |
| `guided_diffusion/respace.py: space_timesteps` | extracted by name |
| `guided_diffusion/train_util.py: get_kl_input` | extracted by name (test oracle for `encode_clip`) |
| `load_utils.py: instantiate_from_config` | imported by the patched `AutoencoderKL` |

"Extracted by name": these modules import heavy, unrelated dependencies at module
level (matplotlib, torchvision, music21, mpi/dist utilities, the rule-guidance
stack). Instead of importing the module, `upstream.py` parses the vendored file
with `ast`, takes the exact source of the named top-level function, and executes
it in a namespace holding only what that function references (numpy, math,
torch, the pretty_midi fork, `MIN_PIANO=21`, `MAX_PIANO=108`, …). The code that
runs is the byte-identical upstream function body; tracebacks point at the
vendored file and line.

## Patch to `taming/models/klvae_pedal.py`

Upstream `AutoencoderKL` subclasses `pytorch_lightning.LightningModule` (upstream
pins Lightning 1.0.8, which does not install on current Python/PyTorch) and imports
`instantiate_from_config` from `taming.main` (which imports Lightning, torchvision
and the training CLI). The patch:

1. drops `import pytorch_lightning as pl`;
2. imports `instantiate_from_config` from the vendored `load_utils` instead of `taming.main`
   (the two functions are identical);
3. subclasses `torch.nn.Module` instead of `pl.LightningModule`.

`encode`, `encode_save`, `decode`, `forward` and `__init__` are otherwise unchanged.
Inference never touches Lightning-only members. Separately, at load time
`diffusion/vae.py` passes `lossconfig = {target: torch.nn.Identity}` so the
training loss (LPIPS, which would download VGG16 weights) is not built; the YAML
file itself is unmodified.

## SHA256 of vendored files (as downloaded at the pinned commit)

```
58bd1dc07eabadcf347002a6e0e4999acfc8b9361a8483d415be5999b22a87a3  datasets/piano_roll_all.py
ec30483aa641d5c1b9cc8910554324949f2288eadd085310d4c312cdda294c73  guided_diffusion/__init__.py
b57ade5d18bd44498ce17416d043e1be98df1d234c2c363216290588629aaf7e  guided_diffusion/dit.py
5c11e688c337d0f2fa3d05167f9db508a2ff80ccc04ff20861bb18362e8bc2ae  guided_diffusion/midi_util.py
b9a509b28c10a52ca3ee8cc48f40205b1d70aecfc95356b540dc88415368c2de  guided_diffusion/respace.py
72a5fb8fdeb0f12babe5eab9c5dc1170dad59e797b28d401d842e78267490f97  guided_diffusion/train_util.py
788e9d2775d1ca465d27488a8b341341db9656666979b62616d55be559ea98b3  LICENSE
7acf043118b124df76fa9601d42998c73733535968e743289217b0b136b4ac9a  load_utils.py
3ca855878d915f9571a7ce39b60615a00d5bcc327d26e7ce80946f5988baada0  music_rule_guidance/music_rules.py
e5c0cb331aa6dca264f8ada2a34e880a45eec6f4de42e9959f3107ca62f92adb  music_rule_guidance/piano_roll_to_chord.py
9524c2a51283425233029e58237cb9f4b77de3724f090fc0b2bbea281a639ab3  pretty_midi/__init__.py
c55976aae688659a2ca127bcf1d506367f9910aea8c94424026d39d61afbf34f  pretty_midi/constants.py
d7f217d12eadf05eb3ef23b65f8164c2b3fd9ec00c6b233a9d3b16eaaa553efa  pretty_midi/containers.py
dfdbe2fb90da003410de296fee6143a55fc1ec41160cd7a916655b4bbe735ee5  pretty_midi/fluidsynth.py
2681f6eeb554728b982bb917744f6024581794c8880afc76ea9e2a7cf40dcb58  pretty_midi/instrument.py
29dec4d7b9f503129078951c8d8017b0c55b83c7e36708b42805a35e49f6c031  pretty_midi/pretty_midi.py
e52dd2b55c8f5da2527a4eba1a17152d4da9e8981631e08ab8532067d850256c  pretty_midi/utilities.py
a18324d3d3a20912bfc7a59a5cef40b6b945369c70ba40dab87ba830f186bd94  taming-transformers/configs/pr/kl/f8-all-onset.yaml
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  taming/__init__.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  taming/models/__init__.py
ed5c00acaff76417fff7b9f5ef2aacd9d16c5052954f9bf9a154ed3b203b82db  taming/models/klvae_pedal.py   (pre-patch)
8c3c03be847e9049b41b5b1cd039332a57a4dbe090b4e35076c91287b7a1b951  taming/modules/diffusionmodules/model.py
a304b343529b915c8d7191f696adcb7bbdd539ea9b9eed30ef0bad6d9565ee28  taming/modules/distributions/distributions.py
```
