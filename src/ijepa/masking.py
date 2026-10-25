import math
import random
import torch


class MultiBlockMasker:
    """Masquage multi-blocs d'I-JEPA sur une grille de patchs (grid_size x grid_size).

    Renvoie des indices de patchs aplatis (ligne * grid_size + colonne).
    Les tailles de blocs sont communes à tout le batch, les positions sont
    tirées indépendamment pour chaque image.
    """

    def __init__(self, grid_size=8, num_targets=4,
                 target_scale=(0.15, 0.2), target_aspect=(0.75, 1.5),
                 context_scale=(0.85, 1.0)):
        self.g = grid_size
        self.num_targets = num_targets
        self.target_scale = target_scale
        self.target_aspect = target_aspect
        self.context_scale = context_scale

    def _block_size(self, scale, aspect):
        area = random.uniform(*scale) * self.g * self.g
        r = random.uniform(*aspect)                  # r = h / w
        h = int(round(math.sqrt(area * r)))
        w = int(round(math.sqrt(area / r)))
        return max(1, min(h, self.g)), max(1, min(w, self.g))

    def __call__(self, batch_size):
        B, g = batch_size, self.g

        # tailles communes au batch
        t_sizes = [self._block_size(self.target_scale, self.target_aspect)
                   for _ in range(self.num_targets)]
        c_h, c_w = self._block_size(self.context_scale, (1.0, 1.0))

        # masques booléens, positions indépendantes par image
        tgt = torch.zeros(B, self.num_targets, g, g, dtype=torch.bool)
        ctx = torch.zeros(B, g, g, dtype=torch.bool)
        for b in range(B):
            for k, (h, w) in enumerate(t_sizes):
                top, left = random.randint(0, g - h), random.randint(0, g - w)
                tgt[b, k, top:top + h, left:left + w] = True
            top, left = random.randint(0, g - c_h), random.randint(0, g - c_w)
            ctx[b, top:top + c_h, left:left + c_w] = True

        # on retire du contexte tout patch appartenant à une cible
        ctx &= ~tgt.any(dim=1)

        # cibles : chaque image a exactement h*w patchs, donc le view est valide
        target_idx = [tgt[:, k].reshape(B, -1).nonzero()[:, 1].view(B, -1)
                      for k in range(self.num_targets)]

        # contexte : nombre variable -> sous-échantillon aléatoire au minimum du batch
        ctx_flat = ctx.reshape(B, -1)
        n_keep = int(ctx_flat.sum(dim=1).min())
        assert n_keep > 0, "contexte vide : revoir les échelles"
        rows = []
        for b in range(B):
            idx = ctx_flat[b].nonzero().squeeze(1)
            keep = idx[torch.randperm(len(idx))[:n_keep]]
            rows.append(keep.sort().values)
        context_idx = torch.stack(rows)

        return context_idx, target_idx