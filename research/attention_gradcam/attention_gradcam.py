# ╔══════════════════════════════════════════════════════════════════════════════════════╗
# ║  ⠀⠀⠀⠀⣠⠶⡒⠒⢬⡲⣮⠂⣆⣀⠀⠀⠀⠀⠀⠀⢀⣤⣴⣦⣤⡀⠀⠀⠀⠀   MATEUS OLIVEIRA                        ║
# ║  ⠀⠀⠀⣀⣥⠠⣿⠆⠐⣻⣾⣿⣿⢷⡄⠀⠀⠀⠀⢠⡿⠋⠉⠉⠙⢿⡄⠀⠀⠀   m203656@dac.unicamp.edu.br             ║
# ║  ⠀⠀⢘⡵⢋⠄⡙⠒⣤⣄⣉⠙⣿⣗⠑⡄⠀⠀⠀⠘⡇⠀⠀⠀⠀⠈⡇⠀⠀⠀   UNICAMP — Universidade Estadual de     ║
# ║  ⠀⣴⢿⡜⢡⡞⢀⢼⣿⣿⣿⣿⣿⣿⠟⣂⠀⠀⢀⣀⠱⡀⠀⠀⠀⢰⠁⠀⠀⠀               Campinas                     ║
# ║  ⠰⢫⢟⡇⢸⡇⢸⢾⣿⣿⣿⣿⣿⣿⡷⠰⠀⢰⡏⠀⠀⢡⠀⠀⢠⠃⠀⠀⠀⠀   IC — Institute of Computing            ║
# ║  ⢰⠁⣿⢣⣿⠇⢀⣿⣿⡿⠿⠤⣭⣥⣶⡆⠀⠸⣷⣤⣠⡾⠀⢀⡇⠀⠀⠀⠀⠀   Computer Science Department              ║
# ║  ⡞⣰⣧⠟⡝⢸⢸⣿⣥⠖⣴⡆⣤⣬⠉⠀⠀⠀⠈⠉⠉⠀⠀⢸⣇⠀⠀⠀⠀⠀   github.com/oliveiraMats2              ║
# ║  ⠀⡿⡟⢸⡇⠸⡄⢹⣿⢸⣿⣇⡏⠟⣰⣄⠀⠀⠀⠀⠀⠀⠀⠀⠉⠉⠁⠀⠀⠀   linkedin.com/in/mateus-eng            ║
# ║  ⠀⠇⣧⠘⡇⠦⣹⣸⣿⡇⡿⡿⣡⣼⣿⣿⣷⣦⣄⡀⠀⠀⣸⣿⣿⠄⠻⢷⣦⠀                                            ║
# ║  ⠀⢀⠘⣇⢹⡸⣿⣿⣿⢹⢃⣠⣿⣿⣿⣿⣿⣿⣿⣿⣆⠀⠑⠋⠉⠀⠀⠈⣿⣧   UNICAMP · IC · 2026                    ║
# ║  ⠀⢸⣿⡌⠘⢷⣿⣿⡏⢀⣾⣿⣿⣿⣿⣿⣿⢻⣿⣿⣿⡆⠀⠀⠀⠀⠀⠀⣿⡿                                            ║
# ║  ⠀⠈⣿⣿⣦⡌⢿⠏⣰⣿⣿⣿⣿⣿⣿⡿⡏⣼⣿⣿⣿⡇⣄⠀⠀⠀⢀⣼⣿⠇                                            ║
# ║  ⠀⠀⠹⣿⣿⢻⡀⣼⣿⣿⢻⣿⣿⣿⣿⡇⡇⢻⣿⣿⣿⡇⣿⣿⣶⣿⣿⠟⠁⠀                                            ║
# ║  ⠀⠀⠀⢻⣿⣦⡓⢿⣿⣿⡆⣿⣿⣿⣿⢃⣶⡸⣿⣿⣿⡇⠀⠉⠉⠁⠀⠀⠀⠀                                            ║
# ║  ⠀⠀⠀⠈⣿⣿⣿⡆⠀⠀⠀⣿⣿⣿⡟⣼⡿⠁⢹⣿⣿⣷⠀⠀⠀⠀⠀⠀⠀⠀                                            ║
# ╚══════════════════════════════════════════════════════════════════════════════════════╝
"""CNN de 3 camadas iniciada por SPiFiL (sem treino), com e sem self-attention sem parametros.

    X = conv3(...)                      (48, 28, 28)
    sem:  z = GAP(X)
    com:  Y = softmax(X X^T / sqrt(C)) X,   z = GAP(Y)

Nao ha classificador, entao o alvo do Grad-CAM e a energia do embedding, 0.5*||z||^2:
"quais regioes mais constroem o vetor que sai da rede".

    python -m research.attention_gradcam.attention_gradcam
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from spifil import ArchSpec, DiversitySelector, LayerSpec, Learner, SpifilDataset, load_encoder
from spifil.superpixels.disf import DISF

from architectures.spifil.spifil import Cropped

ROOT = Path("/dados/home/moliveira/datasets/organized/Eggs")
OUT = Path(__file__).resolve().parent
SIZE = 224
IMPURITY = "000009"
# imagem de VALIDACAO (nao entra no SPiFiL), um ovo de A. lumbricoides com o fundo original
IMAGE_CLASS = "000005"


def self_attention(x):
    """(1, C, H, W) -> Y = softmax(X X^T / sqrt(C)) X, mesmo shape; zero parametros."""
    b, c, h, w = x.shape
    t = x.flatten(2).transpose(1, 2)                      # (1, N, C)
    a = torch.softmax(t @ t.transpose(1, 2) / c**0.5, -1)  # (1, N, N)
    return (a @ t).transpose(1, 2).reshape(b, c, h, w), a[0]


def grad_cam(x, attention, at_conv3):
    """Grad-CAM no mapa que vai para o pooling (ou na conv3, atravessando a atencao)."""
    x = x.clone().requires_grad_(True)
    y = self_attention(x)[0] if attention else x
    target = x if at_conv3 else y
    z = y.mean((2, 3))
    grad = torch.autograd.grad(0.5 * z.pow(2).sum(), target)[0]
    cam = F.relu((grad.mean((2, 3), keepdim=True) * target).sum(1, keepdim=True))
    cam = F.interpolate(cam.detach(), SIZE, mode="bilinear", align_corners=False)[0, 0]
    return cam.numpy()


def main():
    split = json.loads((ROOT / "splits/split1_modehb_raw.json").read_text())
    everything = SpifilDataset.from_folders(ROOT / "raw_modehb/orig", ROOT / "raw_modehb/label")
    by_name = {s.image_path.name: s for s in everything}

    # SPiFiL como no artigo: 1 imagem de TREINO por classe (sem impureza), DISF 50, 5x5 16/32/48
    first = {}
    for name in sorted(split["train"]):
        if name[:6] != IMPURITY:
            first.setdefault(name[:6], by_name[name])
    learn = Learner(
        Cropped(list(first.values()), SIZE),
        ArchSpec(layers=[LayerSpec(kernel_size=5, out_channels=n) for n in (16, 32, 48)]),
        superpixels=DISF(), n_superpixels=50,
        selector=DiversitySelector(alpha=0.5, pool_factor=5),
    )
    learn.fit()
    learn.export(OUT / "spifil_model")
    encoder = load_encoder(OUT / "spifil_model").freeze()

    name = next(n for n in sorted(split["validation"]) if n[:6] == IMAGE_CLASS)
    data = Cropped([by_name[name]], SIZE)
    image, mask = data.load_image(0), data.load_mask(0) > 0
    with torch.no_grad():
        x = encoder(torch.from_numpy(image)[None])
        y, a = self_attention(x)

    n = a.shape[0]
    entropy = -(a * a.clamp_min(1e-12).log()).sum(1).mean() / np.log(n)
    print(f"imagem {name} | SPiFiL em {len(first)} imagens de treino")
    print(f"entrada (1,3,{SIZE},{SIZE}) -> X {tuple(x.shape)} -> A ({n},{n}) -> Y {tuple(y.shape)} -> z ({x.shape[1]},)")
    print(f"parametros: CNN {sum(p.numel() for p in encoder.parameters())} | atencao 0 | A ocupa {a.numel() * 4 / 1e6:.1f} MB")
    print(f"X: min {x.min():.3f} media {x.mean():.3f} max {x.max():.3f}")
    print(f"A: maior peso medio por linha {a.max(1).values.mean():.4f} (uniforme = {1 / n:.4f}) | "
          f"peso em si mesmo {a.diag().mean():.4f} | entropia {entropy:.3f} (1 = uniforme)")
    zx, zy = x.mean((2, 3))[0], y.mean((2, 3))[0]
    print(f"cos(z sem, z com) = {F.cosine_similarity(zx, zy, 0):.4f}")

    cams = {
        "sem atenção": grad_cam(x, False, False),
        "com atenção (mapa Y)": grad_cam(x, True, False),
        "com atenção (na conv3)": grad_cam(x, True, True),
    }
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    axes[0].imshow(image)
    axes[0].contour(mask, levels=[0.5], colors="lime", linewidths=1.5)
    axes[0].set_title("imagem (verde = ovo)")
    print(f"area do ovo: {mask.mean():.1%}")
    for ax, (title, cam) in zip(axes[1:], cams.items()):
        norm = (cam - cam.min()) / (cam.max() - cam.min() + 1e-12)
        inside = cam[mask].sum() / (cam.sum() + 1e-12)
        print(f"{title}: energia do CAM dentro do ovo {inside:.1%} | min/max bruto {cam.min() / (cam.max() + 1e-12):.2f}")
        ax.imshow(image)
        ax.imshow(norm, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ax.contour(mask, levels=[0.5], colors="white", linewidths=1)
        ax.set_title(f"{title}\n{inside:.0%} do calor no ovo")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "gradcam.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
