import numpy as np

# ==============================================================================
# C64 PALETTE & RAMPS
# ==============================================================================
C64_PALETTE_RGB = np.array([
    [0,   0,   0],    # 0: Black
    [255, 255, 255],  # 1: White
    [136, 0,   0],    # 2: Red
    [170, 255, 238],  # 3: Cyan
    [204, 68,  204],  # 4: Purple
    [0,   204, 85],   # 5: Green
    [0,   0,   170],  # 6: Blue
    [238, 238, 119],  # 7: Yellow
    [221, 136, 85],   # 8: Orange
    [102, 68,  0],    # 9: Brown
    [255, 119, 119],  # 10: Light Red
    [51,  51,  51],   # 11: Dark Grey
    [119, 119, 119],  # 12: Medium Grey
    [170, 255, 102],  # 13: Light Green
    [0,   136, 255],  # 14: Light Blue
    [187, 187, 187],  # 15: Light Grey
], dtype=np.float32)

PAL_LUMA = (
    0.299 * C64_PALETTE_RGB[:, 0] +
    0.587 * C64_PALETTE_RGB[:, 1] +
    0.114 * C64_PALETTE_RGB[:, 2]
)

NAMED_RAMPS = {
    "grey ":   [0, 11, 12, 15, 1],
    "blue ":   [0, 6,  14, 3,  1],
    "sepia ":  [0, 9,  8,  7,  1],
    "fire ":   [0, 2,  8,  7,  1],
    "green ":  [0, 11, 5,  13, 1],
    "purple ": [0, 6,  4,  10, 1],
    "amber ":  [0, 9,  8,  15, 1],
    "ice ":    [0, 11, 14, 3,  1],
    "forest ": [0, 9,  5,  13, 1],
    "cyber ":  [0, 6,  4,  3,  1],
}

# ==============================================================================
# DEFAULT CONFIGURATION & DIMENSIONS
# ==============================================================================
DEFAULT_IMAGE_PATH = "img.png"
DEFAULT_RAMP = "grey"
DEFAULT_TOTAL_CHARS = 256
DEFAULT_FORCE_SOLIDS_MODE = 0
DEFAULT_SPLIT_ROW = -1
DEFAULT_SCALE = 4
DEFAULT_HZ = 50
DEFAULT_OUT_NPZ = "img_data.npz"

COLS = 40
ROWS = 25
CELL_W = 4
CELL_H = 8
IMG_W = COLS * CELL_W   # 160
IMG_H = ROWS * CELL_H   # 200
