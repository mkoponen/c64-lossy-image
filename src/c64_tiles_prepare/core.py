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
            if abs(old - target) <= 0.55: old = target
            new = min(max(target, 0.0), 255.0)
            buf[y, x] = new
            err = old - new
            if x + 1 < IMG_W: buf[y, x + 1] += err * (7.0 / 16.0)
            if y + 1 < IMG_H:
                if x > 0: buf[y + 1, x - 1] += err * (3.0 / 16.0)
                buf[y + 1, x] += err * (5.0 / 16.0)
                if x + 1 < IMG_W: buf[y + 1, x + 1] += err * (1.0 / 16.0)
    levels = np.clip(np.round(buf / step), 0, 8).astype(np.int32)
    return orig_gray, levels

def gray_to_ramp_rgb(gray_arr):
    t = np.clip(gray_arr / 255.0, 0.0, 1.0) * 4.0
    idx0 = np.clip(np.floor(t).astype(np.int32), 0, 3)
    idx1 = idx0 + 1
    frac = (t - idx0)[..., None]
    return config.RAMP_RGB[idx0] * (1.0 - frac) + config.RAMP_RGB[idx1] * frac

def _cell_candidates_for_color(cell_levels, c4_choice):
    c0, c1, c2, c3 = config.RAMP_COLORS[1], config.RAMP_COLORS[2], config.RAMP_COLORS[3], (
        config.RAMP_COLORS[0] if c4_choice == 0 else config.RAMP_COLORS[4]
    )
    target_rgb = np.zeros((9, 3), dtype=np.float32)
    for lv in range(9):
        if lv % 2 == 0: target_rgb[lv] = config.RAMP_RGB[lv // 2]
        else: target_rgb[lv] = 0.5 * (config.RAMP_RGB[lv // 2] + config.RAMP_RGB[lv // 2 + 1])
    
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
    A = np.zeros((ROWS, COLS, CELL_H, CELL_W), dtype=np.uint8)
    B = np.zeros((ROWS, COLS, CELL_H, CELL_W), dtype=np.uint8)
    color_ram = np.zeros((ROWS, COLS), dtype=np.uint8)
    for r in range(ROWS):
        for c in range(COLS):
            cell_lv = levels[r * CELL_H:(r + 1) * CELL_H, c * CELL_W:(c + 1) * CELL_W]
            fa0, fb0, err0 = _cell_candidates_for_color(cell_lv, 0)
            fa1, fb1, err1 = _cell_candidates_for_color(cell_lv, 1)
            if err1 < err0:
                A[r, c], B[r, c], color_ram[r, c] = fa1, fb1, 1
            else:
                A[r, c], B[r, c], color_ram[r, c] = fa0, fb0, 0
    return A, B, color_ram

def encode_c64_bitpairs(cell_pal, c4_choice):
    c0, c1, c2 = config.GLOBAL_BG_COLORS[0], config.GLOBAL_BG_COLORS[1], config.GLOBAL_BG_COLORS[2]
    c3 = config.RAMP_COLORS[0] if c4_choice == 0 else config.RAMP_COLORS[4]
    bits = np.zeros((CELL_H, CELL_W), dtype=np.uint8)
    bits[cell_pal == c0] = 0
    bits[cell_pal == c1] = 1
    bits[cell_pal == c2] = 2
    bits[cell_pal == c3] = 3
    return bits

def pattern_key(ba, bb, ctx):
    return (ba.tobytes(), bb.tobytes(), int(ctx))

def _get_cell_context(ba, bb):
    return bool(np.any(ba == 3) or np.any(bb == 3))

def _get_forced_solid_keys(force_solids_mode):
    if force_solids_mode == 0: return []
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
            pattern_key(a3, a0, 0), pattern_key(a0, a1, 2), 
            pattern_key(a1, a2, 2), pattern_key(a2, a3, 1)
        ])
    return forced

def _key_to_disp_rgb(key):
    ba = np.frombuffer(key[0], dtype=np.uint8).reshape(CELL_H, CELL_W)
    bb = np.frombuffer(key[1], dtype=np.uint8).reshape(CELL_H, CELL_W)
    ctx = key[2]
    c3_col = config.RAMP_COLORS[0] if ctx == 0 else config.RAMP_COLORS[4]
    lut = np.array([config.GLOBAL_BG_COLORS[0], config.GLOBAL_BG_COLORS[1], config.GLOBAL_BG_COLORS[2], c3_col], dtype=np.uint8)
    pal_a, pal_b = lut[ba], lut[bb]
    return 0.5 * (C64_PALETTE_RGB[pal_a] + C64_PALETTE_RGB[pal_b])

# ... [Note: For brevity, _perceptual_merge, build_bank_charset, pack_c64_charset, 
# reconstruct_bank_frames, and find_optimal_split are identical to your original code 
# but with RAMP_COLORS -> config.RAMP_COLORS, GLOBAL_BG_COLORS -> config.GLOBAL_BG_COLORS, 
# and C64_PALETTE_RGB -> constants.C64_PALETTE_RGB where applicable] ...

def export_data(args, ramp_name, num_banks, split_row, irq_raster_line, bank_counts, 
                slots_0, screen_0, slots_1, screen_1, color_bytes):
    # File writing logic extracted from main()
    c0_a, c0_b = pack_c64_charset(slots_0)
    screen_full = screen_0 if num_banks == 1 else np.vstack([screen_0, screen_1])
    screen_bytes = screen_full.flatten().tobytes()

    with open("screen.scr", "wb") as f: f.write(screen_bytes)
    with open("color.col", "wb") as f: f.write(color_bytes)
    
    # VChar64 color file
    char_colors = np.full(256, (config.RAMP_COLORS[0] & 0x07) | 0x08, dtype=np.uint8)
    scr_arr = np.frombuffer(screen_bytes, dtype=np.uint8)
    col_arr = np.frombuffer(color_bytes, dtype=np.uint8)
    for si, cv in zip(scr_arr, col_arr):
        char_colors[si] = (cv & 0x07) | 0x08
    with open("char_colors.col", "wb") as f: f.write(char_colors.tobytes())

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
        with open("charset_1_a.chr", "wb") as f: f.write(c1_a)
        with open("charset_1_b.chr", "wb") as f: f.write(c1_b)
        
    np.savez_compressed(args.out_npz, **npz_payload)
    
    split_info = {
        "ramp_name": ramp_name, "ramp_colors": config.RAMP_COLORS,
        "border_color": config.RAMP_COLORS[0], "d021_bg0": config.GLOBAL_BG_COLORS[0],
        "d022_bg1": config.GLOBAL_BG_COLORS[1], "d023_bg2": config.GLOBAL_BG_COLORS[2],
        "num_banks": num_banks, "split_row": split_row, "irq_raster_line": irq_raster_line,
        "bank_char_counts": bank_counts, "free_bytes_per_charset_page": [(256 - c) * 8 for c in bank_counts],
    }
    with open("c64_split_info.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)
        
    return c0_a, c0_b, screen_bytes