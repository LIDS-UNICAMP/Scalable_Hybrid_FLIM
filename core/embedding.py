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

"""embedding.py: leitura do encoder em vetor (`_encode_pooled`), sem dependencia de evaluation/."""
import torch
import torch.nn.functional as F

DEFAULT_EMBED_MODE = "avgpool2d"

# Leituras so de eval (A5, literatura): "spp" piramide avg 1x1+2x2+4x4 (C*21-d), "l2flat"
# L2 por pixel + raiz com sinal antes do flatten, "gem" GeM p=3 no lugar do avg.
# "gem_dense": GeM da penultima + da ultima camada concatenados (leitura densa, A5).
# "avgpool2d_fg" / "gem_fg": o mesmo pooling, mas so nas celulas do mapa que tocam o objeto.
# "gem_tta": media do gem nas 8 rotacoes/flips da imagem (TTA, Shanmugam et al. 2021).
EMBED_MODES = ("avgpool2d", "flatten", "spp", "l2flat", "gem", "gem_dense", "avgpool2d_fg", "gem_fg",
               "gem_tta")


def _encode_pooled(model, inputs: torch.Tensor, mode: str | None = None) -> torch.Tensor:
    """Percorre conv1→…→conv``n_layers``, faz GAP e achata para ``[B, C]``.

    Args:
        model:  Encoder com ``.conv1``…``.conv{n}``, onde ``n`` vem de
                ``model.n_layers`` (default 3) — "conv3" não é mais o último.
        inputs: Batch ``[B, C, H, W]`` já no device do modelo.
        mode:   ``"avgpool2d"`` (default) ou ``"flatten"``; ``None`` usa
                ``DEFAULT_EMBED_MODE``.  Com ``"flatten"`` o
                pooling é pulado e o mapa conv3 raw é achatado direto,
                devolvendo ``[B, C*H*W]``.
    """
    mode = mode or DEFAULT_EMBED_MODE
    if mode not in EMBED_MODES:
        raise ValueError(
            f"embed mode inválido: {mode!r}; use um de {EMBED_MODES}"
        )
    if mode == "gem_tta":
        return torch.stack([_encode_pooled(model, torch.rot90(x, k, (2, 3)), "gem")
                            for x in (inputs, inputs.flip(3)) for k in range(4)]).mean(0)
    out = inputs
    for n in range(1, getattr(model, "n_layers", 3) + 1):
        prev, out = out, getattr(model, f"conv{n}")(out)
    if mode == "gem_dense":
        return torch.cat([F.adaptive_avg_pool2d(z.clamp(min=1e-6).pow(3), 1).pow(1 / 3).flatten(1)
                          for z in (prev, out)], dim=1).detach().cpu()
    if mode in ("avgpool2d_fg", "gem_fg"):
        # fg sem rotulo, o mesmo do recon_bg_weight (autoencoder_flim_module._recon_loss):
        # pixel a mais de 0.04 da mediana da borda; entrada e LAB [0,1] (imagenet_norm off)
        t = inputs.clamp(0, 1)
        edge = torch.cat([t[..., :4, :].flatten(2), t[..., -4:, :].flatten(2),
                          t[..., :4].flatten(2), t[..., -4:].flatten(2)], 2)
        fg = ((t - edge.median(2).values[..., None, None]).norm(dim=1, keepdim=True) > 0.04).float()
        w = F.adaptive_max_pool2d(fg, out.shape[-2:])
        w = torch.where(w.sum((2, 3), keepdim=True) > 0, w, torch.ones_like(w))  # sem objeto: mapa todo
        p = 3 if mode == "gem_fg" else 1
        z = out.clamp(min=1e-6).pow(p) if p > 1 else out
        return ((z * w).sum((2, 3)) / w.sum((2, 3))).pow(1 / p).detach().cpu()
    if mode == "flatten":
        return out.flatten(start_dim=1).detach().cpu()
    if mode == "spp":
        return torch.cat([F.adaptive_avg_pool2d(out, s).flatten(start_dim=1)
                          for s in (1, 2, 4)], dim=1).detach().cpu()
    if mode == "l2flat":
        out = F.normalize(out, dim=1)
        return (out.sign() * out.abs().sqrt()).flatten(start_dim=1).detach().cpu()
    if mode == "gem":
        return F.adaptive_avg_pool2d(out.clamp(min=1e-6).pow(3), 1).pow(1 / 3).flatten(
            start_dim=1).detach().cpu()
    return F.adaptive_avg_pool2d(out, 1).flatten(start_dim=1).detach().cpu()
