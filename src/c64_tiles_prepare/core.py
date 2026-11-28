import json
import numpy as np
from PIL import Image
from collections import Counter

from . import config
from .constants import C64_PALETTE_RGB, COLS, ROWS, CELL_W, CELL_H, IMG_W, IMG_H

def load_and_prep(path):
    """Loads image, resizes to 160x200, and applies 9-level Floyd-Steinberg dithering."""
    img = Image.open(path).convert("L")
    img_small = img.resize((IMG_W, IMG_H), Image.Resampling.BOX)
    orig_gray = np.array(img_small, dtype=np.float32)
    buf = orig_gray.copy()
    step = 255.0 / 8.0
    for y in range(IMG_H):
        for x in range(IMG_W):
            old = buf[y, x]
            target = round(old / step) * step
            if abs(old - target) <= 0.55:
                old = target
            new = min(max(target, 0.0), 255.0)
            buf[y, x] = new
            err = old - new
            if x + 1 < IMG_W:
                buf[y, x + 1] += err * (7.0 / 16.0)
            if y + 1 < IMG_H:
                if x > 0:
                    buf[y + 1, x - 1] += err * (3.0 / 16.0)
                buf[y + 1, x] += err * (5.0 / 16.0)
                if x + 1 < IMG_W:
                    buf[y + 1, x + 1] += err * (1.0 / 16.0)
    levels = np.clip(np.round(buf / step), 0, 8).astype(np.int32)
    return orig_gray, levels

def gray_to_ramp_rgb(gray_arr):
    """Maps 0..255 grayscale array continuously onto the active 5-color C64 ramp RGB space."""
    t = np.clip(gray_arr / 255.0, 0.0, 1.0) * 4.0
    idx0 = np.clip(np.floor(t).astype(np.int32), 0, 3)
    idx1 = idx0 + 1
    frac = (t - idx0)[..., None]
    return config.RAMP_RGB[idx0] * (1.0 - frac) + config.RAMP_RGB[idx1] * frac

def _cell_candidates_for_color(cell_levels, c4_choice):
    """
    Maps 9-step levels (0..8) in a 4x8 cell to C64 palette indices for Frame A and Frame B
    given cell Color RAM choice: c4_choice=0 (RAMP_COLORS[0]) or c4_choice=1 (RAMP_COLORS[4]).
    """
    c0, c1, c2, c3 = config.RAMP_COLORS[1], config.RAMP_COLORS[2], config.RAMP_COLORS[3], (
        config.RAMP_COLORS[0] if c4_choice == 0 else config.RAMP_COLORS[4]
    )
    target_rgb = np.zeros((9, 3), dtype=np.float32)
    for lv in range(9):
        if lv % 2 == 0:
            target_rgb[lv] = config.RAMP_RGB[lv // 2]
        else:
            target_rgb[lv] = 0.5 * (config.RAMP_RGB[lv // 2] + config.RAMP_RGB[lv // 2 + 1])
    
    if c4_choice == 0:
        allowed_a = np.array([c3, c3, c0, c0, c1, c1, c2], dtype=np.uint8)
        allowed_b = np.array([c3, c0, c0, c1, c1, c2, c2], dtype=np.uint8)
    else:
        allowed_a = np.array([c0, c0, c1, c1, c2, c2, c3], dtype=np.uint8)
        allowed_b = np.array([c0, c1, c1, c2, c2, c3, c3], dtype=np.uint8)
        
    cand_rgb = 0.5 * (C64_PALETTE_RGB[allowed_a] + C64_PALETTE_RGB[allowed_b])
    cell_t_rgb = target_rgb[cell_levels]
    diffs = cell_t_rgb[:, :, None, :] - cand_rgb[None, None, :, :]
    sq_err = np.sum(diffs ** 2, axis=-1)
    best_idx = np.argmin(sq_err, axis=-1)
    min_err = np.sum(np.min(sq_err, axis=-1))
    
    yy, xx = np.indices((CELL_H, CELL_W))
    phase = ((yy + xx) & 1) == 1
    fa = allowed_a[best_idx].copy()
    fb = allowed_b[best_idx].copy()
    swap = phase & (fa != fb)
    fa[swap], fb[swap] = fb[swap], fa[swap]
    return fa, fb, float(min_err)

def generate_c64_constrained_frames(levels):
    """Selects optimal per-cell Color RAM choice and generates frames A & B."""
    A = np.zeros((ROWS, COLS, CELL_H, CELL_W), dtype=np.uint8)
    B = np.zeros((ROWS, COLS, CELL_H, CELL_W), dtype=np.uint8)
    color_ram = np.zeros((ROWS, COLS), dtype=np.uint8)
    for r in range(ROWS):
        for c in range(COLS):
            cell_lv = levels[r * CELL_H:(r + 1) * CELL_H, c * CELL_W:(c + 1) * CELL_W]
            fa0, fb0, err0 = _cell_candidates_for_color(cell_lv, 0)
            fa1, fb1, err1 = _cell_candidates_for_color(cell_lv, 1)
            if err1 < err0:
                A[r, c] = fa1
                B[r, c] = fb1
                color_ram[r, c] = 1
            else:
                A[r, c] = fa0
                B[r, c] = fb0
                color_ram[r, c] = 0
    return A, B, color_ram

def encode_c64_bitpairs(cell_pal, c4_choice):
    """Converts C64 palette indices in a 4x8 cell into 2-bit codes (0..3)."""
    c0, c1, c2 = config.GLOBAL_BG_COLORS[0], config.GLOBAL_BG_COLORS[1], config.GLOBAL_BG_COLORS[2]
    c3 = config.RAMP_COLORS[0] if c4_choice == 0 else config.RAMP_COLORS[4]
    bits = np.zeros((CELL_H, CELL_W), dtype=np.uint8)
    bits[cell_pal == c0] = 0
    bits[cell_pal == c1] = 1
    bits[cell_pal == c2] = 2
    bits[cell_pal == c3] = 3
    return bits

def pattern_key(ba, bb, ctx):
    """Unique pattern key including Color RAM context."""
    return (ba.tobytes(), bb.tobytes(), int(ctx))

def _get_cell_context(ba, bb):
    """Returns True if pattern uses bit-pair 3 in either frame."""
    return bool(np.any(ba == 3) or np.any(bb == 3))

def _get_forced_solid_keys(force_solids_mode):
    """Returns ordered list of forced solid pattern keys."""
    if force_solids_mode == 0:
        return []
    forced = []
    for bit_val in (0, 1, 2):
        arr = np.full((CELL_H, CELL_W), bit_val, dtype=np.uint8)
        forced.append(pattern_key(arr, arr, 2))
    arr3 = np.full((CELL_H, CELL_W), 3, dtype=np.uint8)
    forced.append(pattern_key(arr3, arr3, 0))
    forced.append(pattern_key(arr3, arr3, 1))
    if force_solids_mode == 2:
        a3 = np.full((CELL_H, CELL_W), 3, dtype=np.uint8)
        a0 = np.full((CELL_H, CELL_W), 0, dtype=np.uint8)
        a1 = np.full((CELL_H, CELL_W), 1, dtype=np.uint8)
        a2 = np.full((CELL_H, CELL_W), 2, dtype=np.uint8)
        forced.extend([
            pattern_key(a3, a0, 0),
            pattern_key(a0, a1, 2),
            pattern_key(a1, a2, 2),
            pattern_key(a2, a3, 1)
        ])
    return forced

def _key_to_disp_rgb(key):
    """Computes exact 8x4x3 rendered RGB for a pattern key."""
    ba = np.frombuffer(key[0], dtype=np.uint8).reshape(CELL_H, CELL_W)
    bb = np.frombuffer(key[1], dtype=np.uint8).reshape(CELL_H, CELL_W)
    ctx = key[2]
    c3_col = config.RAMP_COLORS[0] if ctx == 0 else config.RAMP_COLORS[4]
    lut = np.array([config.GLOBAL_BG_COLORS[0], config.GLOBAL_BG_COLORS[1], config.GLOBAL_BG_COLORS[2], c3_col], dtype=np.uint8)
    pal_a = lut[ba]
    pal_b = lut[bb]
    return 0.5 * (C64_PALETTE_RGB[pal_a] + C64_PALETTE_RGB[pal_b])

def _perceptual_merge(distinct, counts, bits_A, bits_B, color_ram, orig_rgb,
                      row_start, row_end, max_chars, forced_keys, verbose):
    key_list = distinct
    key_to_idx = {k: i for i, k in enumerate(key_list)}
    n_keys = len(key_list)
    cell_pixels = CELL_W * CELL_H
    disp_rgb_all = np.zeros((n_keys, CELL_H, CELL_W, 3), dtype=np.float32)
    orig_patch_all = np.zeros((n_keys, CELL_H, CELL_W, 3), dtype=np.float32)
    weight_all = np.zeros((n_keys, CELL_H, CELL_W), dtype=np.float32)
    distinctiveness_all = np.zeros(n_keys, dtype=np.float32)
    ctx_all = np.array([k[2] for k in key_list], dtype=np.int32)
    
    for idx, k in enumerate(key_list):
        drgb = _key_to_disp_rgb(k)
        disp_rgb_all[idx] = drgb
        orig_patch_all[idx] = drgb
        weight_all[idx] = 1.0
    
    visited = set()
    for r in range(row_start, row_end):
        for c in range(COLS):
            ba = bits_A[r, c]
            bb = bits_B[r, c]
            ctx = int(color_ram[r, c]) if _get_cell_context(ba, bb) else 2
            k = pattern_key(ba, bb, ctx)
            idx = key_to_idx[k]
            if idx in visited:
                continue
            visited.add(idx)
            op = orig_rgb[r * CELL_H:(r + 1) * CELL_H, c * CELL_W:(c + 1) * CELL_W]
            op_luma = 0.299 * op[:, :, 0] + 0.587 * op[:, :, 1] + 0.114 * op[:, :, 2]
            gy_o, gx_o = np.gradient(op_luma)
            em = np.sqrt(gx_o ** 2 + gy_o ** 2)
            w = np.minimum(1.0 + 1.5 * em, 3.0)
            drgb = disp_rgb_all[idx]
            dl_luma = 0.299 * drgb[:, :, 0] + 0.587 * drgb[:, :, 1] + 0.114 * drgb[:, :, 2]
            quantized = np.round(dl_luma / 32.0).astype(np.int32)
            uv, ca = np.unique(quantized, return_counts=True)
            max_frac = np.max(ca) / cell_pixels
            nl = len(uv)
            probs = ca.astype(np.float64) / cell_pixels
            ent = -np.sum(probs * np.log2(probs + 1e-10))
            max_ent = np.log2(min(nl, 5)) if nl > 1 else 1.0
            norm_ent = ent / max_ent if max_ent > 0 else 0.0
            if nl >= 2 and max_frac > 0.7:
                dist = (1.0 - max_frac) * (nl - 1) * 3.0
            elif nl >= 2:
                dist = norm_ent * 0.5
            else:
                dist = 0.0
            orig_patch_all[idx] = op
            weight_all[idx] = w
            distinctiveness_all[idx] = dist
    
    protected_indices = []
    protected_set = set()
    if forced_keys:
        for fk in forced_keys:
            if fk in key_to_idx:
                idx = key_to_idx[fk]
                protected_indices.append(idx)
                protected_set.add(idx)
    else:
        for i, k in enumerate(key_list):
            a = np.frombuffer(k[0], dtype=np.uint8)
            b = np.frombuffer(k[1], dtype=np.uint8)
            if len(np.unique(a)) == 1 and len(np.unique(b)) == 1 and a[0] == b[0]:
                protected_indices.append(i)
                protected_set.add(i)
    
    if len(protected_indices) > max_chars // 2:
        protected_indices = protected_indices[:max_chars // 2]
        protected_set = set(protected_indices)
    
    other_indices = np.array([i for i in range(n_keys) if i not in protected_set], dtype=np.int64)
    remaining_budget = max_chars - len(protected_indices)
    
    def compute_pair_cost(src_idx, dst_idx):
        s_rgb = disp_rgb_all[src_idx]
        d_rgb = disp_rgb_all[dst_idx]
        s_w = weight_all[src_idx]
        diff = s_rgb[:, None, :, :, :] - d_rgb[None, :, :, :, :]
        rgb_sq = np.sum(diff ** 2, axis=-1)
        spatial = np.sum(s_w[:, None, :, :] * rgb_sq, axis=(2, 3))
        s_mean = np.mean(s_rgb, axis=(1, 2))[:, None, :]
        d_mean = np.mean(d_rgb, axis=(1, 2))[None, :, :]
        bright = np.sum((s_mean - d_mean) ** 2, axis=-1) * 2.0
        total = spatial + bright
        s_ctx = ctx_all[src_idx][:, None]
        d_ctx = ctx_all[dst_idx][None, :]
        incompat = (d_ctx != 2) & (s_ctx != d_ctx)
        total = np.where(incompat, 1e12, total)
        return total
    
    n_other = len(other_indices)
    if n_other <= remaining_budget:
        kept_indices = other_indices.copy()
        tail_indices = np.array([], dtype=np.int64)
    else:
        chunk_size = 256
        merge_costs = np.full(n_other, 1e12, dtype=np.float64)
        for start in range(0, n_other, chunk_size):
            end = min(start + chunk_size, n_other)
            src_chunk = other_indices[start:end]
            for j_start in range(0, n_other, chunk_size):
                j_end = min(j_start + chunk_size, n_other)
                dst_chunk = other_indices[j_start:j_end]
                total = compute_pair_cost(src_chunk, dst_chunk)
                if start == j_start:
                    np.fill_diagonal(total, 1e12)
                chunk_min = np.min(total, axis=1)
                merge_costs[start:end] = np.minimum(merge_costs[start:end], chunk_min)
        no_compat = merge_costs >= 1e11
        freq = np.array([counts[key_list[i]] for i in other_indices], dtype=np.float64)
        merge_costs = np.where(no_compat, 1e11 + freq * 1e6, merge_costs * freq)
        order = np.argsort(-merge_costs)
        kept_indices = other_indices[order[:remaining_budget]]
        tail_indices = other_indices[order[remaining_budget:]]
    
    key_to_slot = {}
    slot = 0
    for i in protected_indices:
        key_to_slot[key_list[i]] = slot
        slot += 1
    for i in kept_indices:
        key_to_slot[key_list[i]] = slot
        slot += 1
    
    all_kept_indices = np.concatenate([np.array(protected_indices, dtype=np.int64), kept_indices])
    usage_counts = np.zeros(len(all_kept_indices), dtype=np.float64)
    kept_dist = distinctiveness_all[all_kept_indices]
    
    if len(tail_indices) > 0:
        T = len(tail_indices)
        batch = 128
        for t0 in range(0, T, batch):
            t1 = min(t0 + batch, T)
            src_batch = tail_indices[t0:t1]
            base_err = compute_pair_cost(src_batch, all_kept_indices)
            dist_penalty = np.zeros_like(base_err)
            distinctive = kept_dist > 0.3
            if np.any(distinctive):
                uc = usage_counts[distinctive][None, :]
                dd = kept_dist[distinctive][None, :]
                pen = (uc ** 1.5) * dd * 30.0
                dist_idx = np.where(distinctive)[0]
                for di, mi in enumerate(dist_idx):
                    dist_penalty[:, mi] = pen[:, di]
            total_err = base_err + dist_penalty
            best = np.argmin(total_err, axis=1)
            for bi, bm in enumerate(best):
                ti = t0 + bi
                key_to_slot[key_list[tail_indices[ti]]] = key_to_slot[key_list[all_kept_indices[bm]]]
                usage_counts[bm] += 1.0
    
    if verbose:
        print(f"  Bank merge: {len(protected_indices)} protected + {len(kept_indices)} kept + "
              f"{len(tail_indices)} merged -> {slot} chars")
    
    return key_to_slot

def build_bank_charset(bits_A, bits_B, color_ram, orig_rgb, row_start, row_end,
                       max_chars, force_solids_mode, verbose=True):
    """Builds a single C64 charset bank (up to 256 chars) for rows [row_start, row_end)."""
    keys = []
    for r in range(row_start, row_end):
        row_keys = []
        for c in range(COLS):
            ba = bits_A[r, c]
            bb = bits_B[r, c]
            ctx = int(color_ram[r, c]) if _get_cell_context(ba, bb) else 2
            row_keys.append(pattern_key(ba, bb, ctx))
        keys.append(row_keys)
    
    counts = Counter(k for row in keys for k in row)
    forced_keys = _get_forced_solid_keys(force_solids_mode)
    forced_set = set(forced_keys)
    for fk in forced_keys:
        if fk not in counts:
            counts[fk] = 0
    
    distinct = list(counts.keys())
    
    if len(distinct) <= max_chars:
        ordered_distinct = forced_keys + [k for k in distinct if k not in forced_set]
        key_to_slot = {k: i for i, k in enumerate(ordered_distinct)}
        if verbose:
            print(f"  Bank lossless: {len(ordered_distinct)} / {max_chars} chars used")
    else:
        key_to_slot = _perceptual_merge(
            distinct, counts, bits_A, bits_B, color_ram, orig_rgb,
            row_start, row_end, max_chars, forced_keys, verbose
        )
    
    num_slots = min(max_chars, max(len(distinct), len(forced_keys)))
    slots = [None] * num_slots
    slot_to_keys = {}
    for key, slot in key_to_slot.items():
        slot_to_keys.setdefault(slot, []).append(key)
    
    for slot, ks in slot_to_keys.items():
        forced_in_slot = [k for k in ks if k in forced_set]
        if forced_in_slot:
            slots[slot] = forced_in_slot[0]
        else:
            slots[slot] = max(ks, key=lambda k: counts[k])
    
    filler = forced_keys[0] if forced_keys else distinct[0]
    for i in range(num_slots):
        if slots[i] is None:
            slots[i] = filler
    
    sub_rows = row_end - row_start
    screen_sub = np.zeros((sub_rows, COLS), dtype=np.uint8)
    for r_idx in range(sub_rows):
        for c in range(COLS):
            screen_sub[r_idx, c] = key_to_slot[keys[r_idx][c]]
    
    return slots, screen_sub

def pack_c64_charset(slots):
    """Packs list of (ba_bytes, bb_bytes, ctx) into C64 hardware 8-byte-per-char binary buffers."""
    n = len(slots)
    charset_a = bytearray(n * 8)
    charset_b = bytearray(n * 8)
    for idx, (ba_bytes, bb_bytes, _ctx) in enumerate(slots):
        ba = np.frombuffer(ba_bytes, dtype=np.uint8).reshape(CELL_H, CELL_W)
        bb = np.frombuffer(bb_bytes, dtype=np.uint8).reshape(CELL_H, CELL_W)
        for y in range(CELL_H):
            byte_a = (int(ba[y, 0]) << 6) | (int(ba[y, 1]) << 4) | (int(ba[y, 2]) << 2) | int(ba[y, 3])
            byte_b = (int(bb[y, 0]) << 6) | (int(bb[y, 1]) << 4) | (int(bb[y, 2]) << 2) | int(bb[y, 3])
            charset_a[idx * 8 + y] = byte_a
            charset_b[idx * 8 + y] = byte_b
    return bytes(charset_a), bytes(charset_b)

def reconstruct_bank_frames(slots, screen_sub, color_sub):
    """Reconstructs C64 palette index arrays from packed charset and screen map."""
    sub_rows = screen_sub.shape[0]
    rec_A = np.zeros((sub_rows * CELL_H, IMG_W), dtype=np.uint8)
    rec_B = np.zeros((sub_rows * CELL_H, IMG_W), dtype=np.uint8)
    c0, c1, c2 = config.GLOBAL_BG_COLORS[0], config.GLOBAL_BG_COLORS[1], config.GLOBAL_BG_COLORS[2]
    for r in range(sub_rows):
        for c in range(COLS):
            slot = int(screen_sub[r, c])
            c3 = config.RAMP_COLORS[0] if color_sub[r, c] == 0 else config.RAMP_COLORS[4]
            lut = np.array([c0, c1, c2, c3], dtype=np.uint8)
            ba = np.frombuffer(slots[slot][0], dtype=np.uint8).reshape(CELL_H, CELL_W)
            bb = np.frombuffer(slots[slot][1], dtype=np.uint8).reshape(CELL_H, CELL_W)
            rec_A[r * CELL_H:(r + 1) * CELL_H, c * CELL_W:(c + 1) * CELL_W] = lut[ba]
            rec_B[r * CELL_H:(r + 1) * CELL_H, c * CELL_W:(c + 1) * CELL_W] = lut[bb]
    return rec_A, rec_B

def find_optimal_split(bits_A, bits_B, color_ram, orig_rgb, total_chars, force_solids_mode):
    """Finds character row split (1..24) minimizing combined RGB error for 2-bank mode."""
    top_budget = 256
    bot_budget = total_chars - 256
    best_row = 14
    best_err = 1e18
    for split_r in range(4, ROWS - 3):
        slots_0, scr_0 = build_bank_charset(
            bits_A, bits_B, color_ram, orig_rgb, 0, split_r,
            top_budget, force_solids_mode, verbose=False
        )
        slots_1, scr_1 = build_bank_charset(
            bits_A, bits_B, color_ram, orig_rgb, split_r, ROWS,
            bot_budget, force_solids_mode, verbose=False
        )
        rA0, rB0 = reconstruct_bank_frames(slots_0, scr_0, color_ram[:split_r])
        rA1, rB1 = reconstruct_bank_frames(slots_1, scr_1, color_ram[split_row:])
        rec_A = np.vstack([rA0, rA1])
        rec_B = np.vstack([rB0, rB1])
        disp_rgb = 0.5 * (C64_PALETTE_RGB[rec_A] + C64_PALETTE_RGB[rec_B])
        err = float(np.sum((orig_rgb - disp_rgb) ** 2))
        if err < best_err:
            best_err = err
            best_row = split_r
    return best_row

def export_data(args, ramp_name, num_banks, split_row, irq_raster_line, bank_counts,
                slots_0, screen_0, slots_1, screen_1, color_bytes):
    """Exports all C64 data files and NPZ bundle."""
    c0_a, c0_b = pack_c64_charset(slots_0)
    screen_full = screen_0 if num_banks == 1 else np.vstack([screen_0, screen_1])
    screen_bytes = screen_full.flatten().tobytes()

    with open("screen.scr", "wb") as f:
        f.write(screen_bytes)
    with open("color.col", "wb") as f:
        f.write(color_bytes)
    
    char_colors = np.full(256, (config.RAMP_COLORS[0] & 0x07) | 0x08, dtype=np.uint8)
    scr_arr = np.frombuffer(screen_bytes, dtype=np.uint8)
    col_arr = np.frombuffer(color_bytes, dtype=np.uint8)
    for si, cv in zip(scr_arr, col_arr):
        char_colors[si] = (cv & 0x07) | 0x08
    with open("char_colors.col", "wb") as f:
        f.write(char_colors.tobytes())

    npz_payload = {
        "num_banks": np.array(num_banks, dtype=np.int32),
        "split_row": np.array(split_row, dtype=np.int32),
        "irq_raster_line": np.array(irq_raster_line, dtype=np.int32),
        "bank_char_counts": np.array(bank_counts, dtype=np.int32),
        "ramp_name": np.array(ramp_name),
        "ramp_colors": np.array(config.RAMP_COLORS, dtype=np.uint8),
        "border_color": np.array(config.RAMP_COLORS[0], dtype=np.uint8),
        "bg_colors": np.array(config.GLOBAL_BG_COLORS, dtype=np.uint8),
        "charset_0_a": np.frombuffer(c0_a, dtype=np.uint8),
        "charset_0_b": np.frombuffer(c0_b, dtype=np.uint8),
        "screen_bytes": np.frombuffer(screen_bytes, dtype=np.uint8),
        "color_bytes": np.frombuffer(color_bytes, dtype=np.uint8),
    }
    
    if num_banks == 2:
        c1_a, c1_b = pack_c64_charset(slots_1)
        npz_payload.update({
            "charset_1_a": np.frombuffer(c1_a, dtype=np.uint8),
            "charset_1_b": np.frombuffer(c1_b, dtype=np.uint8),
        })
        with open("charset_1_a.chr", "wb") as f:
            f.write(c1_a)
        with open("charset_1_b.chr", "wb") as f:
            f.write(c1_b)
        
    np.savez_compressed(args.out_npz, **npz_payload)
    
    split_info = {
        "ramp_name": ramp_name,
        "ramp_colors": list(config.RAMP_COLORS),
        "border_color": config.RAMP_COLORS[0],
        "d021_bg0": config.GLOBAL_BG_COLORS[0],
        "d022_bg1": config.GLOBAL_BG_COLORS[1],
        "d023_bg2": config.GLOBAL_BG_COLORS[2],
        "num_banks": num_banks,
        "split_row": split_row,
        "irq_raster_line": irq_raster_line,
        "bank_char_counts": bank_counts,
        "free_bytes_per_charset_page": [(256 - c) * 8 for c in bank_counts],
    }
    with open("c64_split_info.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)
        
    return c0_a, c0_b, screen_bytes
