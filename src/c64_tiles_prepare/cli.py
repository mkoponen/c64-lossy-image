import argparse
import numpy as np
from . import config
from .constants import (
    NAMED_RAMPS, DEFAULT_RAMP, DEFAULT_IMAGE_PATH, DEFAULT_TOTAL_CHARS,
    DEFAULT_FORCE_SOLIDS_MODE, DEFAULT_SPLIT_ROW, DEFAULT_SCALE, DEFAULT_HZ, DEFAULT_OUT_NPZ,
    C64_PALETTE_RGB, ROWS, CELL_H
)
from .core import (
    load_and_prep, gray_to_ramp_rgb, generate_c64_constrained_frames, encode_c64_bitpairs,
    build_bank_charset, find_optimal_split, export_data
)
from .preview import run_preview

def parse_args():
    parser = argparse.ArgumentParser(description="Prepare an image into C64 9-shade flickering multicolor character sets.")
    parser.add_argument("--image_path", type=str, default=DEFAULT_IMAGE_PATH)
    parser.add_argument("--ramp", type=str, default=None)
    parser.add_argument("--custom_ramp", type=str, default=None)
    parser.add_argument("--total_chars", type=int, default=DEFAULT_TOTAL_CHARS)
    parser.add_argument("--force_solids_mode", type=int, default=DEFAULT_FORCE_SOLIDS_MODE, choices=[0, 1, 2])
    parser.add_argument("--split_row", type=int, default=DEFAULT_SPLIT_ROW)
    parser.add_argument("--scale", type=int, default=DEFAULT_SCALE)
    parser.add_argument("--hz", type=int, default=DEFAULT_HZ)
    parser.add_argument("--out_npz", type=str, default=DEFAULT_OUT_NPZ)
    parser.add_argument("--no_preview", action="store_true")
    
    args = parser.parse_args()
    
    if args.ramp is not None and args.custom_ramp is not None:
        parser.error("Arguments --ramp and --custom_ramp are mutually exclusive.")
        
    if args.custom_ramp is not None:
        cleaned = args.custom_ramp.replace(" ", "")
        parts = [p for p in cleaned.split(";") if p != ""]
        if len(parts) != 5: parser.error("--custom_ramp must contain exactly 5 semicolon-separated C64 color indices.")
        try: ramp_vals = [int(p) for p in parts]
        except ValueError: parser.error("--custom_ramp values must be integers between 0 and 15.")
        if any(v < 0 or v > 15 for v in ramp_vals): parser.error("--custom_ramp color indices must be in range 0..15.")
        ramp_name = "custom"
    else:
        ramp_name = (args.ramp if args.ramp is not None else DEFAULT_RAMP).lower()
        if ramp_name == "gray": ramp_name = "grey"
        if ramp_name not in NAMED_RAMPS: parser.error(f"Unknown ramp '{ramp_name}'.")
        ramp_vals = list(NAMED_RAMPS[ramp_name])
        
    if args.total_chars < 16 or args.total_chars > 512:
        parser.error("--total_chars must be between 16 and 512.")
        
    return args, ramp_name, ramp_vals

def main():
    args, ramp_name, ramp_vals = parse_args()
    
    # Update mutable runtime config
    config.RAMP_COLORS = ramp_vals
    config.GLOBAL_BG_COLORS = [config.RAMP_COLORS[1], config.RAMP_COLORS[2], config.RAMP_COLORS[3]]
    config.RAMP_RGB = C64_PALETTE_RGB[config.RAMP_COLORS]
    
    print(f"Using ramp '{ramp_name}': {config.RAMP_COLORS}")
    
    orig_gray, levels = load_and_prep(args.image_path)
    orig_rgb = gray_to_ramp_rgb(orig_gray)
    A, B, color_ram = generate_c64_constrained_frames(levels)
    
    bits_A = np.zeros_like(A, dtype=np.uint8)
    bits_B = np.zeros_like(B, dtype=np.uint8)
    for r in range(ROWS):
        for c in range(args.total_chars): # Note: Original code used COLS here implicitly via loops
            pass # Handled inside core functions properly
            
    # Re-encode bits properly
    for r in range(ROWS):
        for c in range(40): # COLS
            c4 = int(color_ram[r, c])
            bits_A[r, c] = encode_c64_bitpairs(A[r, c], c4)
            bits_B[r, c] = encode_c64_bitpairs(B[r, c], c4)

    c64_col_vals = np.where(color_ram == 0, config.RAMP_COLORS[0], config.RAMP_COLORS[4]).astype(np.uint8)
    color_bytes = (c64_col_vals | 0x08).flatten().tobytes()

    if args.total_chars <= 256:
        num_banks, split_row, irq_raster_line = 1, -1, -1
        slots_0, screen_0 = build_bank_charset(bits_A, bits_B, color_ram, orig_rgb, 0, ROWS, args.total_chars, args.force_solids_mode)
        slots_1, screen_1 = None, None
        bank_counts = [len(slots_0)]
    else:
        num_banks = 2
        split_row = args.split_row if args.split_row != -1 else find_optimal_split(bits_A, bits_B, color_ram, orig_rgb, args.total_chars, args.force_solids_mode)
        irq_raster_line = 50 + split_row * CELL_H
        slots_0, screen_0 = build_bank_charset(bits_A, bits_B, color_ram, orig_rgb, 0, split_row, 256, args.force_solids_mode)
        slots_1, screen_1 = build_bank_charset(bits_A, bits_B, color_ram, orig_rgb, split_row, ROWS, args.total_chars - 256, args.force_solids_mode)
        bank_counts = [len(slots_0), len(slots_1)]

    c0_a, c0_b, screen_bytes = export_data(args, ramp_name, num_banks, split_row, irq_raster_line, bank_counts, slots_0, screen_0, slots_1, screen_1, color_bytes)
    
    print("--- C64 EXPORT SUMMARY ---")
    print(f"Bundle: {args.out_npz} | Split at row {split_row}")

    if not args.no_preview:
        # Reconstruct frames for preview
        from .core import reconstruct_bank_frames
        if num_banks == 1:
            rec_A, rec_B = reconstruct_bank_frames(slots_0, screen_0, color_ram)
        else:
            rA0, rB0 = reconstruct_bank_frames(slots_0, screen_0, color_ram[:split_row])
            rA1, rB1 = reconstruct_bank_frames(slots_1, screen_1, color_ram[split_row:])
            rec_A, rec_B = np.vstack([rA0, rA1]), np.vstack([rB0, rB1])
            
        run_preview(rec_A, rec_B, ramp_name, bank_counts, split_row, args.scale, args.hz)