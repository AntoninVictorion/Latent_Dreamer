from src.ijepa.masking import MultiBlockMasker


def test_masks():
    B, g = 64, 8
    ctx, tgts = MultiBlockMasker(grid_size=g)(B)

    assert ctx.shape[0] == B and len(tgts) == 4
    assert ctx.min() >= 0 and ctx.max() < g * g

    for t in tgts:
        assert t.shape[0] == B
        assert t.min() >= 0 and t.max() < g * g
        for b in range(B):
            rows, cols = t[b] // g, t[b] % g
            h = int(rows.max() - rows.min() + 1)
            w = int(cols.max() - cols.min() + 1)
            assert h * w == t.shape[1]                         # c'est un rectangle plein
            assert not (set(ctx[b].tolist()) & set(t[b].tolist()))  # pas de chevauchement


if __name__ == "__main__":
    test_masks()
    print("OK")