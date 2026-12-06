#!/usr/bin/env python3
"""Segmentation head for the locally-edited class.

Why this rather than a bigger backbone. Scaling the frozen encoder from DINOv2
ViT-S to ViT-L moved `ai_generated` F1 from 0.775 to 0.802 while `ai_edited` went
0.465 to 0.453, i.e. not at all (paired McNemar S vs L, p = 1.000 overall). That
asymmetry is the signature of information destroyed before the model sees it:
whether a whole image is synthetic is a global property a richer representation
can exploit, whereas a local edit is thrown away by the resize to 224px.

So the fix is resolution plus a stronger training signal. This runs at 448px and
supervises *where* the edit is rather than only *whether* one exists, using the
masks OpenSDI ships. Predicting a mask is a much denser signal than a single
label: an edit covering the measured median of 10.3% of the frame is roughly
20,000 supervised pixels instead of one bit.

Design
------
The encoder stays frozen, so this is still not fine-tuning and cannot drift onto
a dataset shortcut the way the original model did. Only the decoder and the
classifier head train.

    frozen DINOv2 ViT-S/14 @ 448  ->  32x32 patch tokens, 384-dim
      -> decoder (conv + upsample)  ->  448x448 manipulation mask
      -> CLS token + mask summary   ->  3-class logits

Mask supervision covers `real` (all zeros: nothing was altered) and `ai_edited`
(the shipped mask). `ai_generated` is EXCLUDED from the mask loss, because a
fully synthetic image has no meaningful "which pixels were altered" answer and
asserting either all-ones or all-zeros would be inventing a label. It still
participates in the classification loss.
"""

import argparse, json, os, sys

import numpy as np
from PIL import Image

CLASSES = ["real", "ai_generated", "ai_edited"]
EDITED = 2
GENERATED = 1


def smooth_patch_augment(img, rng, n_max=3, frac=(0.03, 0.25)):
    """Make part of a real photo look inpainted without editing it.

    The first real photo the rebuilt model was shown (a conference room, a
    glossy red tablecloth, a laptop lid) came back "ai_edited" with the mask
    on the tablecloth. Every inpainted region in OpenSDI is smooth, low-noise
    and uniformly coloured with a crisp edge against camera pixels, and 4,500
    COCO photos contain too few large glossy surfaces to teach the decoder
    that smoothness alone is not an edit. So: blur, denoise or flat-fill one
    to three random regions of a real image and keep the mask target at zero.
    The decoder then has to find a cue that survives this, most plausibly the
    boundary statistics of actual inpainting.

    Regions are ellipses or rectangles because inpainting masks in OpenSDI are
    object-shaped, not square. Returns a new PIL image.
    """
    from PIL import ImageDraw, ImageFilter
    w, h = img.size
    out = img.copy()
    for _ in range(rng.integers(1, n_max + 1)):
        area = rng.uniform(*frac) * w * h
        ar = rng.uniform(0.5, 2.0)
        pw, ph = int(min(w, (area * ar) ** 0.5)), int(min(h, (area / ar) ** 0.5))
        if pw < 8 or ph < 8:
            continue
        x0, y0 = rng.integers(0, w - pw + 1), rng.integers(0, h - ph + 1)
        box = (int(x0), int(y0), int(x0 + pw), int(y0 + ph))
        region_mask = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(region_mask)
        (d.ellipse if rng.random() < 0.6 else d.rectangle)(box, fill=255)
        kind = rng.integers(0, 3)
        if kind == 0:        # gaussian blur: what a diffusion decoder's output looks like
            patch = out.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(1.5, 5.0))))
        elif kind == 1:      # median: sensor noise removed, edges kept
            patch = out.filter(ImageFilter.MedianFilter(size=int(rng.choice([5, 7, 9]))))
        else:                # flat fill at the region's mean colour, lightly blended
            crop = out.crop(box)
            mean = tuple(int(v) for v in np.asarray(crop).reshape(-1, 3).mean(0))
            patch = Image.blend(out, Image.new("RGB", (w, h), mean), float(rng.uniform(0.3, 0.7)))
        # soften the boundary a little so it is not a trivially detectable hard edge
        region_mask = region_mask.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.5, 2.0))))
        out = Image.composite(patch, out, region_mask)
    return out


def noise_in_mask_augment(img, mask, rng, sigma=(2.0, 8.0)):
    """Mirror of the above for edited images: add sensor-like noise inside the
    inpainted region so 'less noise than its surroundings' is not the cue."""
    a = np.asarray(img).astype(np.float32)
    m = (np.asarray(mask.resize(img.size, Image.NEAREST)) > 127)[..., None]
    a = a + rng.normal(0, rng.uniform(*sigma), a.shape) * m
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def build_decoder(dim):
    """Patch grid up to full resolution. Module-level so evaluation scripts can
    rebuild it from a checkpoint without duplicating the definition."""
    import torch.nn as nn
    import torch.nn.functional as F
    class Decoder(nn.Module):
        """32x32 patch grid up to full resolution."""
        def __init__(self, dim):
            super().__init__()
            def block(i, o):
                return nn.Sequential(nn.Conv2d(i, o, 3, padding=1),
                                     nn.BatchNorm2d(o), nn.GELU())
            self.b = nn.ModuleList([block(dim, 192), block(192, 96),
                                    block(96, 48), block(48, 24)])
            self.head = nn.Conv2d(24, 1, 1)
        def forward(self, f):
            for blk in self.b:
                f = blk(F.interpolate(f, scale_factor=2, mode="bilinear",
                                      align_corners=False))
            return self.head(f)
    return Decoder(dim)


def build_encoder(name, size, device, unfreeze=0):
    """Load an encoder and return ``(encoder, features, dim, grid)``.

    ``features(x)`` maps a batch to ``(patch_feature_map, cls_token)``. Shared by
    training and evaluation so the CLIP token extraction and positional-embedding
    interpolation exist in exactly one place; a second copy is how the original
    codebase ended up with three model builders that disagreed.

    ``unfreeze`` leaves the last that many transformer blocks, and the final
    norm, trainable; everything before them stays frozen. Zero is the frozen
    encoder every earlier run used. The trainable parameters are exposed as
    ``encoder.trainable_params`` so the caller can give them their own learning
    rate, and ``encoder.trainable_keys`` names them for checkpointing.
    """
    import torch
    import torch.nn.functional as F
    is_clip = name.startswith("clip:")
    if is_clip:
        # CLIP has no forward_features, so the visual tower is run manually to
        # reach the patch tokens before pooling. It also loads in fp16 on CUDA,
        # which will not mix with fp32 inputs, hence .float().
        enc, _ = torch.hub.load("openai/CLIP", name.split(":", 1)[1],
                                trust_repo=True)
        enc = enc.float().eval().to(device)
        vis = enc.visual
        patch = vis.conv1.kernel_size[0]
        dim = vis.conv1.out_channels
        native = vis.input_resolution // patch
        grid = size // patch
        assert size % patch == 0, f"size must be a multiple of the {patch}px patch"

        # CLIP's positional embeddings are learned for a fixed input resolution,
        # so running at any other size needs them resampled. Without this the
        # encoder is locked to 224px and a 14x14 grid, which cost 36% of mask IoU
        # against DINOv2's 32x32 at 448px: better features, far coarser grid.
        # Bicubic on the 2D grid is the standard treatment. The class token's
        # embedding is positionless and is carried across untouched.
        pe = vis.positional_embedding
        if grid != native:
            cls_pe, patch_pe = pe[:1], pe[1:]
            patch_pe = patch_pe.reshape(1, native, native, dim).permute(0, 3, 1, 2)
            patch_pe = F.interpolate(patch_pe, size=(grid, grid), mode="bicubic",
                                     align_corners=False)
            patch_pe = patch_pe.permute(0, 2, 3, 1).reshape(grid * grid, dim)
            pe = torch.cat([cls_pe, patch_pe], dim=0)
            print(f"  interpolated CLIP positional embeddings "
                  f"{native}x{native} -> {grid}x{grid}")
        # Detached because a partially unfrozen encoder runs features() with
        # grad enabled, and pe was derived from positional_embedding through
        # an interpolate whose graph would otherwise be walked on every
        # backward and freed after the first.
        pe = pe.detach().to(device)

        def features(x):
            z = vis.conv1(x).reshape(x.size(0), dim, -1).permute(0, 2, 1)
            cls = vis.class_embedding + torch.zeros(x.size(0), 1, z.size(-1),
                                                    dtype=z.dtype, device=z.device)
            z = torch.cat([cls, z], dim=1) + pe
            z = vis.ln_post(vis.transformer(vis.ln_pre(z).permute(1, 0, 2)).permute(1, 0, 2))
            fmap = z[:, 1:, :].transpose(1, 2).reshape(x.size(0), dim, grid, grid)
            return fmap, z[:, 0, :]
    else:
        enc = torch.hub.load("facebookresearch/dinov2", name, verbose=False)
        enc.eval().to(device)
        dim = enc.embed_dim
        grid = size // 14

        def features(x):
            out = enc.forward_features(x)
            fmap = out["x_norm_patchtokens"].transpose(1, 2).reshape(
                x.size(0), dim, grid, grid)
            return fmap, out["x_norm_clstoken"]
    for p in enc.parameters():
        p.requires_grad = False
    if is_clip:
        blocks, final_norm = enc.visual.transformer.resblocks, enc.visual.ln_post
    else:
        blocks, final_norm = enc.blocks, enc.norm
    tail = list(blocks[len(blocks) - unfreeze:]) + [final_norm] if unfreeze else []
    for mod in tail:
        for p in mod.parameters():
            p.requires_grad = True
    named = [(n, p) for n, p in enc.named_parameters() if p.requires_grad]
    enc.trainable_params = [p for _, p in named]
    enc.trainable_keys = [n for n, _ in named]
    if unfreeze:
        print(f"  unfroze last {unfreeze} of {len(blocks)} blocks + final norm: "
              f"{sum(p.numel() for p in enc.trainable_params)/1e6:.1f}M params")
    return enc, features, dim, grid


def make_splits(labels, test_size, val_frac, seed):
    """Train / validation / test indices.

    The test split is the original single call and nothing about it depends on
    `val_frac`, so every run, with or without a validation split, is scored on
    the same images. That is what makes McNemar valid across runs. The
    validation split is carved out of the training indices only, so asking for
    one shrinks training and leaves the test set alone.

    Without one, the best epoch was chosen on the test split itself, which makes
    the reported accuracy slightly optimistic. With one, the epoch (and an abstain
    threshold, via abstain_sweep.py --split val) is chosen here and the test split
    is scored once, at the end.
    """
    from sklearn.model_selection import train_test_split
    tr, te = train_test_split(np.arange(len(labels)), test_size=test_size,
                              random_state=seed, stratify=labels)
    if not val_frac:
        return tr, np.array([], dtype=tr.dtype), te
    tr, va = train_test_split(tr, test_size=val_frac, random_state=seed + 1,
                              stratify=labels[tr])
    return tr, va, te


PAIR_PREFIX = "partial_"


def save_resume(path, state):
    """Write the per-epoch resume state atomically, so a kill mid-write cannot corrupt it.

    Two long runs were killed from outside (the WSL VM restarted) with nothing to resume
    from. This is not bit-identical to an uninterrupted run, because the data order of the
    remaining epochs is redrawn from the restored torch RNG, but it keeps the weights, the
    optimiser and the best epoch so far.
    """
    import torch
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_resume(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False) if os.path.exists(path) else None


def build_extras(listing, val_frac, seed):
    """Entries from a matched extra set (tools/make_matched_fakes.py), plus a validation flag.

    The three images made from one photo share a stem and always land on the same side, so
    validation never holds the twin of a training image. Returns (entries, is_val) with
    entries as (class index, file name).
    """
    stems = sorted({os.path.splitext(n)[0] for c in CLASSES for n in listing[c]})
    k = int(round(len(stems) * val_frac))
    val = (set(np.random.default_rng(seed + 2).choice(stems, size=k, replace=False).tolist())
           if k else set())
    entries, is_val = [], []
    for ci, c in enumerate(CLASSES):
        for n in listing[c]:
            entries.append((ci, n))
            is_val.append(os.path.splitext(n)[0] in val)
    return entries, np.array(is_val, dtype=bool)


def build_pool(listing, max_per_class, mode):
    """The images a run draws from, as (class index, file name) entries.

    listing  {class name: sorted file names}
    mode     off      first max_per_class per class in sorted order (every run
                      before this one; no pairing information)
             paired   same sizes, but the real class starts with the original of
                      every edited image that has one (same stem, `partial_`
                      prefix; OpenSDI edits and keeps the same photograph), then
                      is filled with the other real images in sorted order
             control  identical pool to `paired`; the training-side pairing is
                      broken afterwards by swap_train_originals

    Returns entries, groups, reserve. `groups` gives a pair id to both members of
    a pair and -1 to everything else (None for `off`), and `reserve` is the real
    images outside the pool, which the control draws replacements from.

    Why originals come first: the first 4,500 sorted real images contain only 274
    of the 935 originals, and on those pairs split across train and test the
    model got 0.43 (edited) and 0.49 (real) against about 0.72 overall, i.e. it
    follows the photograph, not the edit.
    """
    cap = (lambda xs: xs[:max_per_class]) if max_per_class else (lambda xs: xs)
    gen, edited = cap(listing["ai_generated"]), cap(listing["ai_edited"])
    if mode == "off":
        real = cap(listing["real"])
        entries = ([(0, n) for n in real] + [(1, n) for n in gen] + [(2, n) for n in edited])
        return entries, None, []
    stem = lambda n: os.path.splitext(n)[0]
    real_by_stem = {stem(n): n for n in listing["real"] if n.startswith(PAIR_PREFIX)}
    originals = {}
    for k, n in enumerate(edited):
        if stem(n) in real_by_stem:
            originals[stem(n)] = (k, real_by_stem[stem(n)])
    orig_names = {rn for _, rn in originals.values()}
    others = [n for n in listing["real"] if n not in orig_names]
    n_other = (max_per_class - len(orig_names)) if max_per_class else len(others)
    real = sorted(list(orig_names) + others[:n_other])
    reserve = others[n_other:]
    gid = {}
    for g, (k, rn) in enumerate(originals.values()):
        gid[(0, rn)] = g
        gid[(2, edited[k])] = g
    entries = ([(0, n) for n in real] + [(1, n) for n in gen] + [(2, n) for n in edited])
    groups = np.array([gid.get(e, -1) for e in entries])
    return entries, groups, reserve


def make_group_splits(labels, groups, test_size, val_frac, seed):
    """Like make_splits, but both members of a pair land on the same side.

    The unit of splitting is the pair (or a single image). Pairs are their own
    stratum, so test and train hold the same share of pairs, and the singles are
    stratified by class as before. With equal singles per class the test split
    stays class-balanced.
    """
    from sklearn.model_selection import train_test_split
    labels, groups = np.asarray(labels), np.asarray(groups)
    unit = np.where(groups >= 0, groups, groups.max() + 1 + np.arange(len(groups)))
    uniq, first = np.unique(unit, return_index=True)
    stratum = np.where(groups[first] >= 0, 3, labels[first])
    u_tr, u_te = train_test_split(np.arange(len(uniq)), test_size=test_size,
                                  random_state=seed, stratify=stratum)
    u_va = np.array([], dtype=u_tr.dtype)
    if val_frac:
        u_tr, u_va = train_test_split(u_tr, test_size=val_frac, random_state=seed + 1,
                                      stratify=stratum[u_tr])
    where = lambda us: np.where(np.isin(unit, uniq[us]))[0]
    return where(u_tr), where(u_va), where(u_te)


def swap_train_originals(entries, groups, reserve, train_idx):
    """The control arm: break the pairing on the training side only.

    Every real original in `train_idx` is replaced by a real image from outside
    the pool, so the control trains on the same number of images per class and
    the same kind of real photographs, but no training image has a twin. The test
    split is not touched, so it is identical to the paired arm's.
    """
    entries, spare = list(entries), [n for n in reserve if n.startswith(PAIR_PREFIX)]
    swapped = 0
    for j in train_idx:
        if groups[j] >= 0 and entries[j][0] == 0:
            entries[j] = (0, spare[swapped])
            swapped += 1
    return entries, swapped


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="data_sources/opensdi")
    ap.add_argument("--mask_dir", default="data_sources/opensdi_masks")
    ap.add_argument("--encoder", default="dinov2_vits14")
    ap.add_argument("--size", type=int, default=448, help="must be a multiple of 14")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-per-class", type=int, default=None,
                    help="cap each class at this many images, taken in sorted "
                         "filename order so the subset is reproducible. Lets one "
                         "directory serve both balanced and imbalanced experiments "
                         "without deleting files.")
    ap.add_argument("--workers", type=int, default=2,
                    help="DataLoader workers. Each forks the parent, which for a "
                         "CUDA-initialised process is expensive in RAM; use 0 on a "
                         "memory-constrained box.")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--test-size", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.0, metavar="F",
                    help="fraction of the TRAINING indices held out as a validation "
                         "split. The test split is unchanged. When set, the best "
                         "epoch is chosen on validation and the test split is scored "
                         "once, with the best weights. 0 keeps the old behaviour "
                         "(epoch chosen on the test split). Frozen encoder only.")
    ap.add_argument("--pairs", choices=["off", "paired", "control"], default="off",
                    help="off: the original pool and random split (every earlier run). "
                         "paired: real class starts with the original of every edited "
                         "image that has one, and a pair is never split across train and "
                         "test. control: the same pool and the same test split, but the "
                         "training-side originals are swapped for unrelated real images, "
                         "so only the pairing differs. Changes the test split.")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <out>/resume.pt, written after every epoch. Frozen "
                         "encoder only. Starts from scratch if there is no resume file.")
    ap.add_argument("--extra-dir", default=None,
                    help="a matched set (real/ai_edited/ai_generated made from the same photos, "
                         "tools/make_matched_fakes.py) added to the TRAINING data only. The test "
                         "split is unchanged. Needs --pairs off.")
    ap.add_argument("--extra-mask-dir", default=None,
                    help="masks for --extra-dir (default: <extra-dir>/masks)")
    ap.add_argument("--out", default="results/mask_head")
    ap.add_argument("--unfreeze", type=int, default=0,
                    help="train the last N encoder blocks. Every eliminated lever "
                         "so far was around a frozen encoder; this is the one the "
                         "OpenSDI paper's own method differs on. It also reopens "
                         "the door to learning generator fingerprints, so the "
                         "cross-generator eval is the result, not the in-domain "
                         "number.")
    ap.add_argument("--enc-lr-scale", type=float, default=0.1,
                    help="encoder learning rate as a fraction of --lr")
    ap.add_argument("--smooth-aug", type=float, default=0.0, metavar="P",
                    help="probability of smooth-patch augmentation on a real "
                         "training image, and of in-mask noise on an edited one. "
                         "See smooth_patch_augment. 0 disables (every earlier run).")
    ap.add_argument("--class-weights", type=float, nargs=3, default=None,
                    metavar=("W_REAL", "W_GEN", "W_EDIT"),
                    help="per-class loss weights. Scaling the data made the "
                         "decoder more sensitive, so the classifier began "
                         "following it into authentic images: real recall fell "
                         "0.798 to 0.591 with the lost images going to "
                         "ai_edited. Upweighting real counteracts that.")
    args = ap.parse_args()
    if not args.encoder.startswith("clip:"):
        assert args.size % 14 == 0, "DINOv2 patches are 14px"
    # Restoring the best epoch for the final test pass only handles the decoder
    # and classifier. Partly unfrozen encoder weights are not restored here.
    assert not (args.val_frac and args.unfreeze), "--val-frac needs a frozen encoder"
    assert 0.0 <= args.val_frac < 1.0

    import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
    from PIL import Image
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)

    listing = {c: sorted(os.listdir(os.path.join(args.data_dir, c))) for c in CLASSES}
    entries, groups, reserve = build_pool(listing, args.max_per_class, args.pairs)
    labels = np.array([ci for ci, _ in entries])
    if args.pairs == "off":
        tr, va, te = make_splits(labels, args.test_size, args.val_frac, args.seed)
    else:
        tr, va, te = make_group_splits(labels, groups, args.test_size, args.val_frac, args.seed)
        n_pairs = int(len(set(groups[groups >= 0])))
        side = lambda idx: set(groups[idx][groups[idx] >= 0])
        straddle = len((side(tr) | side(va)) & side(te))
        print(f"  pairs: {n_pairs}  in train {len(side(tr))}  val {len(side(va))}  test {len(side(te))}"
              f"  split across sets {straddle}")
        assert straddle == 0
        if args.pairs == "control":
            entries, n_swapped = swap_train_originals(entries, groups, reserve,
                                                      np.concatenate([tr, va]))
            print(f"  control: {n_swapped} training-side originals swapped for unrelated real images")
    files = [os.path.join(args.data_dir, CLASSES[ci], n) for ci, n in entries]
    if args.extra_dir:
        assert args.pairs == "off", "--extra-dir is only wired to --pairs off"
        ex_listing = {c: sorted(os.listdir(os.path.join(args.extra_dir, c))) for c in CLASSES}
        ex_entries, ex_val = build_extras(ex_listing, args.val_frac, args.seed)
        n0 = len(entries)
        entries = list(entries) + ex_entries
        files += [os.path.join(args.extra_dir, CLASSES[ci], n) for ci, n in ex_entries]
        labels = np.array([ci for ci, _ in entries])
        tr = np.concatenate([tr, n0 + np.flatnonzero(~ex_val)])
        va = np.concatenate([va, n0 + np.flatnonzero(ex_val)]).astype(tr.dtype)
        print(f"  extra set {args.extra_dir}: {len(ex_entries)} images "
              f"({int((~ex_val).sum())} train, {int(ex_val.sum())} val), per class "
              f"{np.bincount([ci for ci, _ in ex_entries], minlength=3).tolist()}")
    files = np.array(files)
    print(f"  {len(files)} images  train {len(tr)}  val {len(va)}  test {len(te)}  "
          f"test class counts {np.bincount(labels[te], minlength=3).tolist()}")
    # The exact split, next to the checkpoint, so evaluation scripts read it
    # instead of rebuilding it (the pair modes cannot be rebuilt from a seed alone).
    rel = lambda idx: [f"{CLASSES[entries[j][0]]}/{entries[j][1]}" for j in idx]
    json.dump({"mode": args.pairs, "seed": args.seed, "train": rel(tr), "val": rel(va),
               "test": rel(te)}, open(os.path.join(args.out, "split.json"), "w"))

    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    class DS(Dataset):
        def __init__(self, idx, augment=False):
            self.idx, self.augment = idx, augment
        def __len__(self): return len(self.idx)
        def __getitem__(self, i):
            j = self.idx[i]
            y = int(labels[j])
            img = Image.open(files[j]).convert("RGB")
            stem = os.path.splitext(os.path.basename(files[j]))[0]
            mp = os.path.join(args.mask_dir, stem + ".png")
            if not os.path.exists(mp) and args.extra_dir:
                mp = os.path.join(args.extra_mask_dir or os.path.join(args.extra_dir, "masks"), stem + ".png")
            m = Image.open(mp).convert("L") if (y == EDITED and os.path.exists(mp)) else None
            if self.augment and args.smooth_aug > 0:
                # Per-item generator seeded from the index and epoch-independent
                # draw, so workers do not replay one another's random stream.
                rng = np.random.default_rng((args.seed, int(j), int(torch.randint(0, 2**31, (1,)))))
                if y == 0 and rng.random() < args.smooth_aug:
                    img = smooth_patch_augment(img, rng)
                elif y == EDITED and m is not None and rng.random() < args.smooth_aug:
                    img = noise_in_mask_augment(img, m, rng)
            img = img.resize((args.size, args.size), Image.BILINEAR)
            x = norm(transforms.functional.to_tensor(img))
            if m is not None:
                m = m.resize((args.size, args.size), Image.NEAREST)
                mask = (torch.from_numpy(np.array(m)).float() / 255.0 > 0.5).float()
            else:
                mask = torch.zeros(args.size, args.size)
            # generated images get no mask supervision, flagged here
            return x, y, mask, float(y != GENERATED)


    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc, features, dim, grid = build_encoder(args.encoder, args.size, device,
                                             unfreeze=args.unfreeze)
    print(f"  {args.encoder} @ {args.size}px -> {grid}x{grid} grid, {dim}-dim")

    cw = (torch.tensor(args.class_weights, dtype=torch.float32).to(device)
          if args.class_weights else None)
    if cw is not None:
        print(f"  class weights: {args.class_weights}")

    # The decoder doubles four times, and its output is then resized to
    # args.size, so the grid does not have to land on the input size exactly.
    # Warn when the mismatch is large, because a big resize wastes decoder
    # capacity or invents detail that is not there.
    if abs(grid * 16 - args.size) / args.size > 0.30:
        print(f"  warning: decoder reaches {grid*16}px but target is {args.size}px")
    dec = build_decoder(dim).to(device)
    # classifier sees the pooled encoder token plus what the mask says
    clf = nn.Sequential(nn.Linear(dim + 3, 256), nn.GELU(), nn.Linear(256, 3)).to(device)
    groups = [{"params": list(dec.parameters()) + list(clf.parameters()), "lr": args.lr}]
    if enc.trainable_params:
        groups.append({"params": enc.trainable_params, "lr": args.lr * args.enc_lr_scale})
    opt = torch.optim.AdamW(groups)

    def dice_bce(logit, target, valid):
        if valid.sum() == 0:
            return logit.sum() * 0.0
        l, t = logit[valid > 0], target[valid > 0]
        bce = F.binary_cross_entropy_with_logits(l, t)
        p = torch.sigmoid(l)
        inter = (p * t).sum(dim=(1, 2))
        dice = 1 - (2 * inter + 1) / (p.sum(dim=(1, 2)) + t.sum(dim=(1, 2)) + 1)
        return bce + dice.mean()

    if args.smooth_aug > 0:
        print(f"  smooth-patch augmentation on real / in-mask noise on edited, p={args.smooth_aug}")
    dl_tr = DataLoader(DS(tr, augment=True), batch_size=args.batch, shuffle=True, num_workers=args.workers)
    dl_te = DataLoader(DS(te), batch_size=args.batch, shuffle=False, num_workers=args.workers)
    dl_va = (DataLoader(DS(va), batch_size=args.batch, shuffle=False, num_workers=args.workers)
             if args.val_frac else None)
    selection_loader = dl_va if args.val_frac else dl_te

    def evaluate(loader):
        dec.eval(); clf.eval()
        preds, trues, ious, probs = [], [], [], []
        with torch.no_grad():
            for x, y, m, v in loader:
                x, m = x.to(device), m.to(device)
                fmap, cls = features(x)
                up = F.interpolate(dec(fmap), size=(args.size, args.size),
                                   mode="bilinear", align_corners=False).squeeze(1)
                prob = torch.sigmoid(up)
                summary = torch.stack([prob.mean((1, 2)), prob.amax((1, 2)),
                                       (prob > 0.5).float().mean((1, 2))], dim=1)
                logits = clf(torch.cat([cls, summary], 1))
                probs.append(F.softmax(logits, dim=1).cpu().numpy())
                preds += logits.argmax(1).cpu().tolist()
                trues += y.tolist()
                for k in range(x.size(0)):
                    if y[k].item() == EDITED:
                        p_, t_ = (prob[k] > 0.5).float(), m[k]
                        inter = (p_ * t_).sum().item()
                        union = ((p_ + t_) > 0).float().sum().item()
                        ious.append(inter / union if union else 0.0)
        return (np.array(trues), np.array(preds),
                float(np.mean(ious)) if ious else float("nan"),
                np.concatenate(probs) if probs else np.zeros((0, 3)))

    history, best = [], {"accuracy": -1.0}
    start_ep = 0
    resume_path = os.path.join(args.out, "resume.pt")
    if args.resume:
        assert not args.unfreeze, "--resume handles the frozen encoder only"
        st = load_resume(resume_path)
        if st is None:
            print("  --resume: no resume file, starting from scratch")
        else:
            assert st["encoder"] == args.encoder and st["size"] == args.size, "resume file is from another setup"
            dec.load_state_dict(st["decoder"]); clf.load_state_dict(st["classifier"])
            opt.load_state_dict(st["optimizer"])
            history, best, start_ep = st["history"], st["best"], st["epoch"]
            torch.set_rng_state(st["rng"])
            if torch.cuda.is_available() and st.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(st["cuda_rng"])
            print(f"  resumed after epoch {start_ep}/{args.epochs}, best so far epoch "
                  f"{best.get('epoch')} (acc {best['accuracy']:.4f})", flush=True)
    for ep in range(start_ep, args.epochs):
        dec.train(); clf.train(); tot = 0.0
        for bi, (x, y, m, v) in enumerate(dl_tr):
            x, y, m, v = x.to(device), y.to(device), m.to(device), v.to(device)
            # Autograd only records from the first tensor that requires grad,
            # so with a partly unfrozen encoder the frozen prefix still costs
            # no activation memory. The encoder stays in eval mode either way:
            # neither backbone has dropout or batch statistics to switch.
            with torch.set_grad_enabled(args.unfreeze > 0):
                fmap, cls = features(x)
            logit = dec(fmap).squeeze(1)
            up = F.interpolate(logit.unsqueeze(1), size=(args.size, args.size),
                               mode="bilinear", align_corners=False).squeeze(1)
            prob = torch.sigmoid(up)
            summary = torch.stack([prob.mean((1, 2)), prob.amax((1, 2)),
                                   (prob > 0.5).float().mean((1, 2))], dim=1)
            loss = dice_bce(up, m, v) + F.cross_entropy(clf(torch.cat([cls, summary], 1)), y, weight=cw)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * x.size(0)
            if (bi + 1) % 200 == 0:
                print(f"    batch {bi+1}/{len(dl_tr)}", flush=True)
        # Evaluate every epoch. 'Loss still falling' does not imply accuracy is
        # still improving, and the difference decides whether to train longer.
        trues, preds, miou, probs = evaluate(selection_loader)
        acc = float((trues == preds).mean())
        f1e = float(f1_score(trues, preds, average=None, labels=[0, 1, 2])[EDITED])
        history.append({"epoch": ep + 1, "loss": tot / len(tr), "accuracy": acc,
                        "ai_edited_f1": f1e, "mask_iou": miou})
        star = ""
        if acc > best["accuracy"]:
            best = {"epoch": ep + 1, "accuracy": acc, "ai_edited_f1": f1e,
                    "mask_iou": miou, "trues": trues, "preds": preds,
                    "probs": probs}
            # Keep the weights of the best epoch, not the last, so threshold
            # work later needs no retraining.
            ck = {"decoder": dec.state_dict(), "classifier": clf.state_dict(),
                  "encoder": args.encoder, "size": args.size, "epoch": ep + 1,
                  "unfreeze": args.unfreeze}
            if enc.trainable_keys:
                # Only the tensors that moved; the rest reload from torch.hub.
                sd = enc.state_dict()
                ck["encoder_state"] = {k: sd[k].cpu() for k in enc.trainable_keys}
            torch.save(ck, os.path.join(args.out, "best_model.pth"))
            if args.val_frac:
                # In memory, so the final test pass needs no reload from disk.
                best["state"] = {
                    "decoder": {k: v.detach().cpu().clone() for k, v in dec.state_dict().items()},
                    "classifier": {k: v.detach().cpu().clone() for k, v in clf.state_dict().items()}}
            star = "  <- best"
        print(f"  epoch {ep+1:>3}/{args.epochs}  loss {tot/len(tr):.4f}  "
              f"acc {acc:.4f}  ai_edited F1 {f1e:.4f}  IoU {miou:.4f}{star}", flush=True)
        if not args.unfreeze:
            save_resume(resume_path, {
                "epoch": ep + 1, "encoder": args.encoder, "size": args.size,
                "decoder": dec.state_dict(), "classifier": clf.state_dict(),
                "optimizer": opt.state_dict(), "history": history, "best": best,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None})

    val_accuracy = None
    if args.val_frac:
        # Epoch was chosen on validation. Keep those arrays for threshold work,
        # then score the test split once with the best weights.
        val_accuracy = best["accuracy"]
        np.save(os.path.join(args.out, "val_probs.npy"), best["probs"])
        np.save(os.path.join(args.out, "val_y_true.npy"), np.array(best["trues"]))
        dec.load_state_dict(best["state"]["decoder"])
        clf.load_state_dict(best["state"]["classifier"])
        t_, p_, i_, pr_ = evaluate(dl_te)
        best = dict(best, trues=t_, preds=p_, mask_iou=i_, probs=pr_)
        print(f"\n  validation accuracy at best epoch: {val_accuracy:.4f}  (test scored once below)")
    trues, preds, miou = best["trues"], best["preds"], best["mask_iou"]
    print(f"\n  best epoch: {best['epoch']}/{args.epochs}")
    f1 = f1_score(trues, preds, average=None, labels=[0, 1, 2])
    acc = float((trues == preds).mean())
    print(f"\n  accuracy {acc:.4f}")
    for c, v in zip(CLASSES, f1):
        print(f"    {c:<14} F1 {v:.4f}")
    print(f"  ai_edited mask IoU (n={int((trues == EDITED).sum())}): {miou:.4f}")

    np.save(os.path.join(args.out, "probs.npy"), best["probs"])
    np.save(os.path.join(args.out, "y_true.npy"), np.array(trues))
    np.save(os.path.join(args.out, "y_pred.npy"), np.array(preds))
    json.dump({"encoder": args.encoder, "size": args.size, "epochs": args.epochs,
               "accuracy": acc, "f1": {c: float(v) for c, v in zip(CLASSES, f1)},
               "ai_edited_mask_iou": miou, "n_masks_scored": int((trues == EDITED).sum()),
               "best_epoch": best["epoch"], "history": history,
               "unfreeze": args.unfreeze, "enc_lr_scale": args.enc_lr_scale,
               "smooth_aug": args.smooth_aug,
               "val_frac": args.val_frac, "val_accuracy": val_accuracy,
               "pairs": args.pairs,
               "selection_split": "val" if args.val_frac else "test",
               "note": ("frozen encoder; " if not args.unfreeze else
                        f"last {args.unfreeze} encoder blocks trained at "
                        f"{args.enc_lr_scale}x lr; ")
                       + "decoder and classifier trained; "
                       + ("best epoch chosen on a validation split, test scored once"
                          if args.val_frac else
                          "reported figures are from the best epoch by accuracy "
                          "on the test split itself")},
              open(os.path.join(args.out, "training_summary.json"), "w"), indent=2)
    print(f"  saved -> {args.out}")


if __name__ == "__main__":
    main()
