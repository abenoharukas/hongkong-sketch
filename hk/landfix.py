"""Remove water the painter invented on land, and clean stray open-harbour debris.

The pixel LoRA was captioned with turquoise water and obliged on hillsides: the
southern mountain band of Hong Kong Island (and flat sunlit park lawns) can
come back with invented lakes where the source plate is dry forest or lawn,
often cut off by straight lines along sampling window boundaries.

This script:
  1. Identifies the real harbour directly from waterfix.py's flat harbour
     colour (never touching Victoria Harbour, real coastlines, or ferry piers).
  2. Optionally removes ultra-thin 3D-mesh seam lines, tiny specks, and
     open-water floating hallucinations whose underlying Google 3D plate is
     harbour water (--clean-harbour).
  3. Finds invented lakes on dry green hillsides (strictly green foliage:
     G > R + 6 and G > B + 10, so teal pier roofs are never touched) and warm
     sunlit dry lawns painted bright cyan, and refills them using
     cosine-feathered overlapping patches of 100%-pure painted forest canopy
     (zero buildings/roads) or smooth park lawn, modulated by real hill
     shading without bleeding onto adjacent real buildings.

    python hk/landfix.py hk/art-v2-wf.png --source hk/plate-v2.png --out hk/art-v2.png --clean-harbour
"""

import argparse

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

Image.MAX_IMAGE_PIXELS = None


def box_dilate(m, k):
    return ndi.maximum_filter1d(
        ndi.maximum_filter1d(m, k, axis=0, mode="constant", cval=0),
        k, axis=1, mode="constant", cval=0,
    )


def box_erode(m, k):
    return ndi.minimum_filter1d(
        ndi.minimum_filter1d(m, k, axis=0, mode="constant", cval=0),
        k, axis=1, mode="constant", cval=0,
    )


def fill_holes_fast(mask):
    """O(N) 2D binary hole fill."""
    bg_lab, bg_n = ndi.label(~mask)
    edge_ids = np.unique(np.concatenate([
        bg_lab[0, :], bg_lab[-1, :], bg_lab[:, 0], bg_lab[:, -1],
    ]))
    is_edge = np.zeros(bg_n + 1, dtype=bool)
    is_edge[edge_ids[edge_ids > 0]] = True
    return ~is_edge[bg_lab]


def detect_harbour_mask(art):
    """Detect waterfix.py's flat harbour mask directly from exact-flat pixels."""
    same_x = np.all(art[:, :-1] == art[:, 1:], axis=-1)
    same_y = np.all(art[:-1, :] == art[1:, :], axis=-1)
    flat = np.zeros(art.shape[:2], dtype=bool)
    flat[:-1, :-1] = same_x[:-1, :] & same_y[:, :-1]
    pts = art[flat][::32]
    if len(pts) < 1000:
        return np.zeros(art.shape[:2], dtype=bool), None
    keys = (pts[:, 0].astype(np.int32) << 16) | (pts[:, 1].astype(np.int32) << 8) | pts[:, 2].astype(np.int32)
    vals, counts = np.unique(keys, return_counts=True)
    top = int(vals[counts.argmax()])
    colour = np.array([(top >> 16) & 255, (top >> 8) & 255, top & 255], dtype=np.uint8)
    mask = np.all(art == colour, axis=-1)
    lab, n = ndi.label(mask)
    if not n:
        return np.zeros(art.shape[:2], dtype=bool), None
    sizes = np.bincount(lab.ravel())
    edge_ids = set(np.unique(np.concatenate([
        lab[:16].ravel(), lab[-16:].ravel(), lab[:, :16].ravel(), lab[:, -16:].ravel(),
    ])).tolist())
    edge_ids.discard(0)
    keep = np.zeros(n + 1, dtype=bool)
    for i in edge_ids:
        if sizes[i] >= 50000:
            keep[i] = True
    return keep[lab], colour


def clean_harbour_debris(art, src, harbour_mask, colour):
    """Remove thin edge strips, 3D-mesh seam lines, specks, and sea-house hallucinations."""
    if colour is None or not harbour_mask.any():
        return art, 0
    H, W = harbour_mask.shape
    sr, sg, sb = src[..., 0].astype(np.int16), src[..., 1].astype(np.int16), src[..., 2].astype(np.int16)
    src_water = (sg > sr + 18) & (sb > sr + 18)

    # 1. Clean thin <=12px frame-border strips on open harbour edges (detaches real edge headlands)
    edge_band = np.zeros((H, W), dtype=bool)
    edge_band[:12, :] = True
    edge_band[-12:, :] = True
    edge_band[:, :12] = True
    edge_band[:, -12:] = True
    near_harb = box_dilate(harbour_mask, 25)
    edge_wipe = edge_band & (~harbour_mask) & near_harb & box_dilate(src_water, 7)

    hm = harbour_mask | edge_wipe
    dry = ~hm
    lab, n = ndi.label(dry)
    if not n:
        if not edge_wipe.any():
            return art, 0
        out = art.copy()
        out[edge_wipe] = colour
        return out, int(edge_wipe.sum())

    sizes = np.bincount(lab.ravel())
    slices = ndi.find_objects(lab)
    wipe = np.zeros(n + 1, dtype=bool)
    for i, slc in enumerate(slices, 1):
        if slc is None:
            continue
        area = int(sizes[i])
        if area >= 250000:
            continue
        sy, sx = slc
        h = sy.stop - sy.start
        w = sx.stop - sx.start
        touches_edge = (sy.start == 0 or sy.stop == H or sx.start == 0 or sx.stop == W)
        fill = area / max(1, h * w)
        span = max(h, w)

        if not touches_edge and area < 750:
            wipe[i] = True
            continue
        if fill < 0.12 and span >= 220 and area < 60000:
            wipe[i] = True
            continue

        # Only inspect blobs surrounded by harbour water
        py0, py1 = max(0, sy.start - 5), min(H, sy.stop + 5)
        px0, px1 = max(0, sx.start - 5), min(W, sx.stop + 5)
        if hm[py0:py1, px0:px1].mean() < 0.15:
            continue

        sub_m = (lab[sy, sx] == i)
        w_src = float(src_water[sy, sx][sub_m].mean())
        ap = art[sy, sx][sub_m].astype(np.int16)
        g_art = float(((ap[:, 1] > ap[:, 0] + 8) & (ap[:, 1] > ap[:, 2] + 8)).mean())

        # Protect real long breakwaters (e.g. Yau Ma Tei / Causeway Bay Typhoon Shelters)
        is_breakwater = (span >= 800 and 0.08 <= fill <= 0.42 and area >= 30000 and w_src < 0.60)
        if is_breakwater:
            continue

        if touches_edge and area < 60000 and w_src >= 0.55:
            # Clipped barge-turned-building hallucination touching outer sea frame
            wipe[i] = True
        elif not touches_edge and area < 200000 and w_src >= 0.41:
            # Bloated floating sea-house / barge-turned-villa cluster over plate water
            wipe[i] = True
        elif not touches_edge and area < 200000 and g_art >= 0.18 and w_src >= 0.30:
            # Floating green-tree mini-island hallucinated on melted 3D barge photogrammetry
            wipe[i] = True

    wipe_mask = edge_wipe | (wipe[lab] if wipe.any() else False)
    if not np.any(wipe_mask):
        return art, 0
    # Also absorb light-blue anti-aliased water halos directly bordering wiped debris
    ar, ag, ab = art[..., 0].astype(np.int16), art[..., 1].astype(np.int16), art[..., 2].astype(np.int16)
    water_halo = ((ab - ar) > 18) & ((ag - ar) > 10)
    wipe_mask = wipe_mask | (box_dilate(wipe_mask, 11) & water_halo)
    out = art.copy()
    out[wipe_mask] = colour
    return out, int(wipe_mask.sum())


def water_of(pixels, source, harbour_mask, min_area=3500):
    """Painted water where the source is dry forested hillside or warm sunlit lawn."""
    src = source.astype(np.int16)
    art = pixels.astype(np.int16)
    sr, sg, sb = src[..., 0], src[..., 1], src[..., 2]
    ar, ag, ab = art[..., 0], art[..., 1], art[..., 2]

    # Blue/teal painted water on the art
    blueish = ((ab - ar) > 30) & ((ag - ar) > 12)
    bright_cyan = ((ab - ar) > 45) & ((ag - ar) > 35)
    # Mountain foliage (allows atmospheric blue haze where G ~= B, but excludes bright cyan roofs sb > 140)
    green_hill = (sg > sr + 6) & (sg >= sb - 6) & (sb < 140)
    # Warm sunlit dry grass/event-space lawn (e.g. Tamar / Central Harbourfront Event Space)
    warm_lawn_src = (sr > sb + 15) & (sg > sb + 15) & (np.abs(sr - sg) < 25) & (sr > 80) & (sr < 185)

    # Fast 4x-downsampled distance transform from real harbour:
    # Protect every pier/wharf/waterfront roof within 150px of Victoria Harbour!
    if harbour_mask.any():
        h4 = harbour_mask[::4, ::4]
        d4 = ndi.distance_transform_edt(~h4) * 4.0
        dist_harb = np.repeat(np.repeat(d4, 4, axis=0), 4, axis=1)[:art.shape[0], :art.shape[1]]
        near_harbour_hill = dist_harb < 150.0
        near_harbour_lawn = dist_harb < 48.0
    else:
        near_harbour_hill = np.zeros(art.shape[:2], dtype=bool)
        near_harbour_lawn = np.zeros(art.shape[:2], dtype=bool)

    # 1. Forested hillside invented lakes (inland from harbour piers)
    cand_hill = blueish & green_hill & ~near_harbour_hill
    closed_hill = box_erode(box_dilate(cand_hill, 17), 17)
    closed_hill = fill_holes_fast(closed_hill) & ~near_harbour_hill

    lab, n = ndi.label(closed_hill)
    keep_hill = np.zeros(art.shape[:2], dtype=bool)
    if n:
        sizes = np.bincount(lab.ravel())
        green_counts = np.bincount(lab[green_hill].ravel(), minlength=n + 1)
        valid = np.zeros(n + 1, dtype=bool)
        for i in range(1, n + 1):
            if sizes[i] >= min_area and (green_counts[i] / max(1, sizes[i])) >= 0.42:
                valid[i] = True
        keep_hill = valid[lab]

    # Real bright/neutral buildings & towers in art (NEVER overwrite these with trees!)
    mx_a = pixels.max(-1).astype(np.float32)
    mn_a = pixels.min(-1).astype(np.float32)
    sat_a = np.where(mx_a > 0, (mx_a - mn_a) / np.maximum(mx_a, 1e-6), 0.0)
    luma_a = 0.299 * art[..., 0] + 0.587 * art[..., 1] + 0.114 * art[..., 2]
    is_tower = ((sat_a < 0.17) & (mx_a > 105)) | ((ar - ag) > 10) | (luma_a > 192)
    tower_guard = box_dilate(is_tower, 5)

    # Expand hill mask slightly to absorb fake lake shoreline rims, ONLY on blueish or green_hill pixels
    # and NEVER over bright/neutral residential towers!
    hill_mask = box_dilate(keep_hill, 13) & (blueish | green_hill) & ~near_harbour_hill & ~tower_guard
    hill_mask = box_erode(box_dilate(hill_mask, 5), 5) & (blueish | green_hill) & ~near_harbour_hill & ~tower_guard

    # 2. Large invented cyan lagoon on flat sunlit dry park lawn (e.g. Central Harbourfront Event Space)
    soft_blue = ((ab - ar) > 22) & ((ag - ar) > 10)
    cand_lawn = bright_cyan & warm_lawn_src & ~near_harbour_lawn & ~hill_mask
    closed_lawn = box_erode(box_dilate(cand_lawn, 11), 11)
    closed_lawn = fill_holes_fast(closed_lawn) & ~near_harbour_lawn
    lab_l, nl = ndi.label(closed_lawn)
    lawn_mask = np.zeros(art.shape[:2], dtype=bool)
    if nl:
        sizes_l = np.bincount(lab_l.ravel())
        warm_counts = np.bincount(lab_l[warm_lawn_src].ravel(), minlength=nl + 1)
        valid_l = np.zeros(nl + 1, dtype=bool)
        for i in range(1, nl + 1):
            if sizes_l[i] >= 12000 and (warm_counts[i] / max(1, sizes_l[i])) >= 0.45:
                valid_l[i] = True
        keep_l = valid_l[lab_l]
        # Dilate generously into any remaining soft-blue lagoon rim, excluding buildings & harbour
        lawn_mask = (keep_l | (box_dilate(keep_l, 29) & soft_blue)) & ~near_harbour_lawn & ~tower_guard
        lawn_mask = fill_holes_fast(lawn_mask) & ~near_harbour_lawn & ~tower_guard

    return hill_mask, lawn_mask


def sample_donors(pixels, source, exclude_mask, size=128, want=24, mode="canopy"):
    """Pick 100%-pure painted forest canopy or smooth park lawn squares (zero buildings/roads)."""
    h, w = exclude_mask.shape
    g = pixels.astype(np.float32)
    gy = np.abs(np.diff(g, axis=0)).mean(-1)
    gx = np.abs(np.diff(g, axis=1)).mean(-1)
    edge = np.zeros((h, w), np.float32)
    edge[:-1] += gy
    edge[:, :-1] += gx

    ar, ag, ab = pixels[..., 0].astype(np.int16), pixels[..., 1].astype(np.int16), pixels[..., 2].astype(np.int16)
    sr, sg, sb = source[..., 0].astype(np.int16), source[..., 1].astype(np.int16), source[..., 2].astype(np.int16)
    mx = pixels.max(-1).astype(np.float32)
    mn = pixels.min(-1).astype(np.float32)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)

    # Strictly forbid any building/roof/road/water pixel inside a canopy donor!
    non_tree = (
        ((sat < 0.14) & (mx > 88))    # white/grey roofs, towers, roads
        | ((ar - ag) > 8)             # warm beige/orange/red buildings
        | ((ab - ag) > 4)             # blue/teal water or glass
    )
    green_src = (sg > sr + 6) & (sg > sb + 10)
    green_art = (ag > ar + 6) & (ag > ab + 6)
    luma_art = 0.299 * pixels[..., 0] + 0.587 * pixels[..., 1] + 0.114 * pixels[..., 2]
    dark_ink = luma_art < 68.0

    step = max(32, size // 3)
    cands = []
    for y in range(0, h - size, step):
        for x in range(0, w - size, step):
            if exclude_mask[y:y + size, x:x + size].any():
                continue
            if non_tree[y:y + size, x:x + size].mean() > 0.004:
                continue
            if green_src[y:y + size, x:x + size].mean() < 0.94:
                continue
            if green_art[y:y + size, x:x + size].mean() < 0.72:
                continue
            score = float(edge[y:y + size, x:x + size].mean())
            l_std = float(luma_art[y:y + size, x:x + size].std())
            ink_f = float(dark_ink[y:y + size, x:x + size].mean())
            if mode == "lawn":
                if score > 8.0 or l_std > 14.0:
                    continue
                cands.append((-score, y, x))
            else:
                # Reject flat mowed grass / sports pitches, rank crisp dark-inked olive tree clusters highest
                if score < 8.0 or l_std < 14.0:
                    continue
                cands.append((score + l_std * 0.6 + ink_f * 120.0, y, x))
    cands.sort(reverse=True)
    picked, donors = [], []
    for score, y, x in cands:
        if len(picked) >= want:
            break
        if all(abs(y - py) + abs(x - px) > size * 0.65 for _, py, px in picked):
            picked.append((score, y, x))
            donors.append(pixels[y:y + size, x:x + size].astype(np.float32))
    return donors


def synthesize_texture(donors, h, w, seed, patch_size=128, overlap=48):
    """Tile overlapping donors with smooth cosine feathering (zero grid seams, no dark borders)."""
    rng = np.random.default_rng(seed)
    stride = patch_size - overlap
    t = np.linspace(0.0, np.pi, overlap, dtype=np.float32)
    w_edge = np.clip(0.5 - 0.5 * np.cos(t), 0.02, 1.0)

    acc = np.zeros((h, w, 3), np.float32)
    wsum = np.zeros((h, w, 1), np.float32)
    dsize = donors[0].shape[0]

    ys = list(range(0, max(1, h - patch_size + 1), stride))
    if not ys or ys[-1] + patch_size < h:
        ys.append(max(0, h - patch_size))
    xs = list(range(0, max(1, w - patch_size + 1), stride))
    if not xs or xs[-1] + patch_size < w:
        xs.append(max(0, w - patch_size))

    for yi, ty in enumerate(ys):
        ey = min(ty + patch_size, h)
        ph = ey - ty
        ry = np.ones(ph, np.float32)
        if yi > 0:
            n = min(overlap, ph)
            ry[:n] = w_edge[:n]
        if ey < h:
            n = min(overlap, ph)
            ry[-n:] = w_edge[:n][::-1]
        for xi, tx in enumerate(xs):
            ex = min(tx + patch_size, w)
            pw = ex - tx
            rx = np.ones(pw, np.float32)
            if xi > 0:
                n = min(overlap, pw)
                rx[:n] = w_edge[:n]
            if ex < w:
                n = min(overlap, pw)
                rx[-n:] = w_edge[:n][::-1]
            win = np.outer(ry, rx)[..., None]

            d = donors[int(rng.integers(len(donors)))]
            oy = int(rng.integers(max(1, dsize - patch_size + 1)))
            ox = int(rng.integers(max(1, dsize - patch_size + 1)))
            p = d[oy:oy + ph, ox:ox + pw]
            if rng.random() < 0.5:
                p = p[:, ::-1]
            if rng.random() < 0.5:
                p = p[::-1]
            acc[ty:ey, tx:ex] += p * win
            wsum[ty:ey, tx:ex] += win

    return acc / np.maximum(wsum, 1e-6)


def refill_mask(out, pixels, mask, src, harbour_mask, donors, patch_size, overlap, protect_buildings=True):
    """Refill every blob in `mask` using `donors`, never washing over real buildings."""
    lab, n = ndi.label(mask)
    slices = ndi.find_objects(lab)
    H, W = mask.shape
    src_grey = src.astype(np.float32).mean(-1)

    ar, ag, ab = pixels[..., 0].astype(np.int16), pixels[..., 1].astype(np.int16), pixels[..., 2].astype(np.int16)
    blueish_or_green = (((ab - ar) > 22) & ((ag - ar) > 8)) | ((ag > ar + 4) & (ag > ab + 4))

    for i, slc in enumerate(slices, 1):
        if slc is None:
            continue
        sy, sx = slc
        y0 = max(0, sy.start - 10)
        y1 = min(H, sy.stop + 10)
        x0 = max(0, sx.start - 10)
        x1 = min(W, sx.stop + 10)
        sub_blob = (lab[y0:y1, x0:x1] == i)
        if int(sub_blob.sum()) < 64:
            continue

        tex = synthesize_texture(donors, y1 - y0, x1 - x0, seed=i * 9973 + y0,
                                 patch_size=patch_size, overlap=overlap)

        sub_src = src_grey[y0:y1, x0:x1]
        lum = ndi.gaussian_filter(sub_src, 21)
        ref = float(np.median(lum[sub_blob]))
        tone = np.clip(lum / max(ref, 1.0), 0.80, 1.16)[..., None]
        filled = np.clip(tex * tone, 0, 255)

        # Gentle 2.5px feather only within replaceable pixels; never bleed onto real towers
        alpha = ndi.gaussian_filter(sub_blob.astype(np.float32), 2.5)
        alpha = np.clip(alpha * 1.35, 0.0, 1.0)
        alpha[harbour_mask[y0:y1, x0:x1]] = 0.0
        if protect_buildings:
            # Outside the core blob, do not green-wash non-green/non-blueish buildings/roads
            protect = (~sub_blob) & (~blueish_or_green[y0:y1, x0:x1])
            alpha[protect] = 0.0
        a3 = alpha[..., None]
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1.0 - a3) + filled * a3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-area", type=int, default=3500)
    ap.add_argument("--clean-harbour", action="store_true",
                    help="Also wipe thin 3D-mesh seam lines, tiny specks, and open-water hallucinations")
    a = ap.parse_args()

    with Image.open(a.image) as im:
        art = np.asarray(im.convert("RGB"))
    with Image.open(a.source) as im:
        src = np.asarray(im.convert("RGB"))
    if art.shape != src.shape:
        raise SystemExit("art and source must be the same size")

    harbour_mask, harbour_colour = detect_harbour_mask(art)
    print(f"real harbour: {harbour_mask.mean() * 100:.2f}% of frame, colour {harbour_colour}")

    wiped = 0
    if a.clean_harbour:
        art, wiped = clean_harbour_debris(art, src, harbour_mask, harbour_colour)
        if wiped:
            harbour_mask = harbour_mask | np.all(art == harbour_colour, axis=-1)
        print(f"cleaned open-harbour debris: {wiped} px")

    hill_mask, lawn_mask = water_of(art, src, harbour_mask, min_area=a.min_area)
    if not hill_mask.any() and not lawn_mask.any() and not wiped:
        raise SystemExit("no invented water found")

    out = art.astype(np.float32)
    excl = hill_mask | lawn_mask | harbour_mask

    if hill_mask.any():
        canopy = sample_donors(art, src, excl, size=128, want=24, mode="canopy")
        print(f"sampled {len(canopy)} crisp dark-inked 128x128 forest canopy donors (zero buildings/pitches)")
        if not canopy:
            raise SystemExit("no pure canopy donors found")
        # Tight 12px overlap keeps every pixel-art tree crown crisp without airbrush clouding
        refill_mask(out, art, hill_mask, src, harbour_mask, canopy, patch_size=128, overlap=12, protect_buildings=True)

    if lawn_mask.any():
        # Match exact adjacent flat painted park grass with a tight 1.5px edge feather
        lab_l, nl = ndi.label(lawn_mask)
        slices_l = ndi.find_objects(lab_l)
        ar, ag, ab = art[..., 0].astype(np.int16), art[..., 1].astype(np.int16), art[..., 2].astype(np.int16)
        grass_px = (ag > ar + 8) & (ag > ab + 20) & (ag > 110) & (ag < 200)
        for i, slc in enumerate(slices_l, 1):
            if slc is None:
                continue
            sy, sx = slc
            y0, y1 = max(0, sy.start - 40), min(art.shape[0], sy.stop + 40)
            x0, x1 = max(0, sx.start - 40), min(art.shape[1], sx.stop + 40)
            sub_blob = (lab_l[y0:y1, x0:x1] == i)
            ring = box_dilate(sub_blob, 55) & ~sub_blob & grass_px[y0:y1, x0:x1]
            if ring.sum() > 100:
                col = np.median(art[y0:y1, x0:x1][ring], axis=0).astype(np.float32)
            else:
                col = np.array([138.0, 166.0, 88.0], dtype=np.float32)
            print(f"filled lawn lagoon #{i} ({int(sub_blob.sum())} px) with adjacent flat grass RGB={col.round(1)}")
            alpha = ndi.gaussian_filter(sub_blob.astype(np.float32), 1.4)
            alpha = np.clip(alpha * 1.5, 0.0, 1.0)
            alpha[harbour_mask[y0:y1, x0:x1]] = 0.0
            a3 = alpha[..., None]
            out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1.0 - a3) + col * a3

    dst = a.out or a.image
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(dst)
    print(f"{dst}: hill lakes {hill_mask.mean() * 100:.2f}%, lawn lagoons {lawn_mask.mean() * 100:.2f}% refilled")


if __name__ == "__main__":
    main()
