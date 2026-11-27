#!/usr/bin/env python3
"""
kickass-exporter.py 
Reads img_data.npz (and optional VChar64-edited raw .chr/.scr files on disk),
and generates a KickAssembler-compatible .asm data file with memory layout
and VIC-II $D018 / raster IRQ constants.
"""

import argparse
import os
import numpy as np


def format_asm_bytes(data_bytes, bytes_per_line=16):
    lines = []
    for i in range(0, len(data_bytes), bytes_per_line):
        chunk = data_bytes[i:i + bytes_per_line]
        hex_vals = ",".join(f"${b:02x}" for b in chunk)
        lines.append(f"    .byte {hex_vals}")
    return "\n".join(lines)


def calc_d018(vic_bank_base, screen_addr, charset_addr):
    screen_offset = (screen_addr - vic_bank_base) // 0x0400
    charset_offset = (charset_addr - vic_bank_base) // 0x0800
    if not (0 <= screen_offset <= 15) or not (0 <= charset_offset <= 7):
        raise ValueError(
            f"Invalid VIC-II offsets for screen=${screen_addr:04x}, charset=${charset_addr:04x} "
            f"in bank ${vic_bank_base:04x}"
        )
    return (screen_offset << 4) | (charset_offset << 1)


def parse_args():
    p = argparse.ArgumentParser(description="Export C64 bundle to KickAssembler .asm")
    p.add_argument("--npz_path", type=str, default="img_data.npz", help="Input .npz bundle")
    p.add_argument("--out_asm", type=str, default="img_data.asm", help="Output KickAssembler .asm file")
    p.add_argument("--vic_bank", type=lambda x: int(x, 0), default=0x4000,
                   help="VIC-II 16KB bank base address (default: 0x4000)")
    p.add_argument("--sync_raw", type=str, default="true",
                   help="Sync VChar64-edited .chr/.scr files from disk if present (true/false)")
    return p.parse_args()


def _get_npz_bytes(data, *keys):
    for k in keys:
        if k in data:
            return data[k].tobytes()
    raise KeyError(f"None of the expected keys {keys} found in .npz archive (available: {list(data.keys())})")


def main():
    args = parse_args()
    sync_raw = args.sync_raw.strip().lower() in ("1", "true", "yes", "on")
    base_dir = os.path.dirname(os.path.abspath(args.npz_path))

    if not os.path.exists(args.npz_path):
        raise FileNotFoundError(f"Bundle not found: {args.npz_path}")

    data = np.load(args.npz_path, allow_pickle=False)

    num_banks = int(data["num_banks"]) if "num_banks" in data else 1
    split_row = int(data["split_row"]) if "split_row" in data else 25
    irq_raster_line = int(data["irq_raster_line"]) if "irq_raster_line" in data else 0
    bg_colors = [int(x) for x in data["bg_colors"]] if "bg_colors" in data else [11, 12, 15]
    border_color = int(data["border_color"]) if "border_color" in data else 0
    bank_char_counts = [int(x) for x in data["bank_char_counts"]] if "bank_char_counts" in data else [256]

    screen_bytes = _get_npz_bytes(data, "screen_bytes", "screen")
    color_bytes = _get_npz_bytes(data, "color_bytes", "color")

    # Sync screen.scr if edited externally in VChar64
    scr_path = os.path.join(base_dir, "screen.scr")
    if sync_raw and os.path.exists(scr_path):
        raw_scr = np.fromfile(scr_path, dtype=np.uint8).tobytes()
        if len(raw_scr) == 1000:
            screen_bytes = raw_scr

    # Sync color.col if edited externally
    col_path = os.path.join(base_dir, "color.col")
    if sync_raw and os.path.exists(col_path):
        raw_col = np.fromfile(col_path, dtype=np.uint8).tobytes()
        if len(raw_col) == 1000:
            color_bytes = raw_col

    charsets_a = []
    charsets_b = []

    if num_banks == 1:
        ca = _get_npz_bytes(data, "charset_0_a", "charset_a")
        cb = _get_npz_bytes(data, "charset_0_b", "charset_b")
        for fn, target in [("charset_a.chr", "a"), ("charset_b.chr", "b")]:
            p = os.path.join(base_dir, fn)
            if sync_raw and os.path.exists(p):
                raw = np.fromfile(p, dtype=np.uint8).tobytes()
                if len(raw) > 0:
                    if target == "a":
                        ca = raw
                    else:
                        cb = raw
        charsets_a.append(ca)
        charsets_b.append(cb)
    else:
        for b in range(num_banks):
            ca = _get_npz_bytes(data, f"charset_{b}_a")
            cb = _get_npz_bytes(data, f"charset_{b}_b")
            for fn, target in [(f"charset_{b}_a.chr", "a"), (f"charset_{b}_b.chr", "b")]:
                p = os.path.join(base_dir, fn)
                if sync_raw and os.path.exists(p):
                    raw = np.fromfile(p, dtype=np.uint8).tobytes()
                    if len(raw) > 0:
                        if target == "a":
                            ca = raw
                        else:
                            cb = raw
            charsets_a.append(ca)
            charsets_b.append(cb)

    bank = args.vic_bank
    if bank not in (0x0000, 0x4000, 0x8000, 0xC000):
        raise ValueError("vic_bank must be 0x0000, 0x4000, 0x8000, or 0xC000")

    dd00_val = 3 - (bank // 0x4000)

    asm = []
    asm.append("// Auto-generated by kickass-exporter.py")
    asm.append("#importonce")
    asm.append("")
    asm.append(f".const NUM_BANKS = {num_banks}")
    asm.append(f".const SPLIT_ROW = {split_row}")
    asm.append(f".const IRQ_SPLIT_LINE = {irq_raster_line}")
    asm.append(f".const IRQ_SPLIT_TRIGGER_LINE = {max(0, irq_raster_line - 2)}")
    asm.append("")
    asm.append(f".const VIC_BANK_BASE = ${bank:04x}")
    asm.append(f".const CIA2_DD00_VAL = ${dd00_val:02x}")
    asm.append(f".const BORDER_COLOR = ${border_color:02x}")
    asm.append(f".const BG_COLOR_0 = ${bg_colors[0]:02x} // $D021")
    asm.append(f".const BG_COLOR_1 = ${bg_colors[1]:02x} // $D022")
    asm.append(f".const BG_COLOR_2 = ${bg_colors[2]:02x} // $D023")
    asm.append("")

    if num_banks == 1:
        c0a_addr = bank + 0x0000
        c0b_addr = bank + 0x0800
        scr_addr = bank + 0x1000
        d018_a = calc_d018(bank, scr_addr, c0a_addr)
        d018_b = calc_d018(bank, scr_addr, c0b_addr)

        asm.append(f".const CHARSET_0_A_ADDR = ${c0a_addr:04x}")
        asm.append(f".const CHARSET_0_B_ADDR = ${c0b_addr:04x}")
        asm.append(f".const SCREEN_ADDR = ${scr_addr:04x}")
        asm.append(f".const VIC_D018_TOP_A = ${d018_a:02x}")
        asm.append(f".const VIC_D018_TOP_B = ${d018_b:02x}")
        asm.append("")

        free_bytes = 2048 - len(charsets_a[0])
        asm.append(f'* = CHARSET_0_A_ADDR "Charset 0 Frame A ({bank_char_counts[0]} chars, {free_bytes}B free after)"')
        asm.append("charset_0_a:")
        asm.append(format_asm_bytes(charsets_a[0]))
        asm.append("")

        asm.append(f'* = CHARSET_0_B_ADDR "Charset 0 Frame B ({bank_char_counts[0]} chars, {free_bytes}B free after)"')
        asm.append("charset_0_b:")
        asm.append(format_asm_bytes(charsets_b[0]))
        asm.append("")
    else:
        c0a_addr = bank + 0x0000
        c0b_addr = bank + 0x0800
        c1a_addr = bank + 0x1000
        c1b_addr = bank + 0x1800
        scr_addr = bank + 0x2000

        d018_top_a = calc_d018(bank, scr_addr, c0a_addr)
        d018_top_b = calc_d018(bank, scr_addr, c0b_addr)
        d018_bot_a = calc_d018(bank, scr_addr, c1a_addr)
        d018_bot_b = calc_d018(bank, scr_addr, c1b_addr)

        asm.append(f".const CHARSET_0_A_ADDR = ${c0a_addr:04x}")
        asm.append(f".const CHARSET_0_B_ADDR = ${c0b_addr:04x}")
        asm.append(f".const CHARSET_1_A_ADDR = ${c1a_addr:04x}")
        asm.append(f".const CHARSET_1_B_ADDR = ${c1b_addr:04x}")
        asm.append(f".const SCREEN_ADDR = ${scr_addr:04x}")
        asm.append(f".const VIC_D018_TOP_A = ${d018_top_a:02x}")
        asm.append(f".const VIC_D018_TOP_B = ${d018_top_b:02x}")
        asm.append(f".const VIC_D018_BOT_A = ${d018_bot_a:02x}")
        asm.append(f".const VIC_D018_BOT_B = ${d018_bot_b:02x}")
        asm.append("")

        free0 = 2048 - len(charsets_a[0])
        free1 = 2048 - len(charsets_a[1])

        asm.append(f'* = CHARSET_0_A_ADDR "Charset 0 Frame A ({bank_char_counts[0]} chars, {free0}B free after)"')
        asm.append("charset_0_a:")
        asm.append(format_asm_bytes(charsets_a[0]))
        asm.append("")

        asm.append(f'* = CHARSET_0_B_ADDR "Charset 0 Frame B ({bank_char_counts[0]} chars, {free0}B free after)"')
        asm.append("charset_0_b:")
        asm.append(format_asm_bytes(charsets_b[0]))
        asm.append("")

        asm.append(f'* = CHARSET_1_A_ADDR "Charset 1 Frame A ({bank_char_counts[1]} chars, {free1}B free after)"')
        asm.append("charset_1_a:")
        asm.append(format_asm_bytes(charsets_a[1]))
        asm.append("")

        asm.append(f'* = CHARSET_1_B_ADDR "Charset 1 Frame B ({bank_char_counts[1]} chars, {free1}B free after)"')
        asm.append("charset_1_b:")
        asm.append(format_asm_bytes(charsets_b[1]))
        asm.append("")

    asm.append('* = SCREEN_ADDR "Screen RAM (1000 bytes)"')
    asm.append("screen_data:")
    asm.append(format_asm_bytes(screen_bytes))
    asm.append("")

    asm.append('* = * "Color RAM source data (1000 bytes, copied to $D800)"')
    asm.append("color_data:")
    asm.append(format_asm_bytes(color_bytes))
    asm.append("")

    with open(args.out_asm, "w", encoding="utf-8") as f:
        f.write("\n".join(asm))

    print(f"Generated {args.out_asm} successfully (banks={num_banks}, sync_raw={sync_raw}).")


if __name__ == "__main__":
    main()
