import sys
import numpy as np

def check_pygame_ce():
    """
    Checks if pygame-ce is installed. 
    Raises ImportError if the original pygame is installed instead.
    Returns True if pygame-ce is available, False if no pygame is installed.
    """
    try:
        import pygame
    except ImportError:
        return False
    
    import importlib.metadata
    try:
        importlib.metadata.version("pygame-ce")
        return True
    except importlib.metadata.PackageNotFoundError:
        raise ImportError(
            "Detected original 'pygame', but this project strictly requires 'pygame-ce'. "
            "Please run: pip uninstall pygame && pip install pygame-ce"
        )

def run_preview(rec_A, rec_B, ramp_name, bank_counts, split_row, scale, hz):
    if not check_pygame_ce():
        print("Pygame-ce not installed; skipping interactive preview (headless mode).")
        print("To enable preview, install with: pip install .[preview]")
        return

    import pygame
    from . import config
    from .constants import C64_PALETTE_RGB, CELL_H, IMG_W, IMG_H

    pygame.init()
    win_w = IMG_W * 2 * scale
    win_h = IMG_H * scale
    screen = pygame.display.set_mode((win_w, win_h))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 14, bold=True)

    rgb_A = np.repeat(C64_PALETTE_RGB[rec_A].astype(np.uint8), 2, axis=1)
    rgb_B = np.repeat(C64_PALETTE_RGB[rec_B].astype(np.uint8), 2, axis=1)
    
    surf_A = pygame.transform.scale(pygame.surfarray.make_surface(np.transpose(rgb_A, (1, 0, 2))), (win_w, win_h))
    surf_B = pygame.transform.scale(pygame.surfarray.make_surface(np.transpose(rgb_B, (1, 0, 2))), (win_w, win_h))

    interlace_arr = np.zeros((win_h, win_w, 3), dtype=np.uint8)
    up_A = np.repeat(np.repeat(rgb_A, scale, axis=0), scale, axis=1)
    up_B = np.repeat(np.repeat(rgb_B, scale, axis=0), scale, axis=1)
    half = max(1, scale // 2)
    for y in range(IMG_H):
        y0 = y * scale
        interlace_arr[y0:y0 + half] = up_A[y0:y0 + half]
        interlace_arr[y0 + half:y0 + scale] = up_B[y0 + half:y0 + scale]
    surf_interlace = pygame.surfarray.make_surface(np.transpose(interlace_arr, (1, 0, 2)))

    mode = "flicker"
    show_split = True
    show_hud = True
    frame_toggle = 0
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_i:
                    mode = "interlace" if mode != "interlace" else "flicker"
                elif event.key == pygame.K_SPACE:
                    if mode == "flicker": mode = "paused_A"
                    elif mode == "paused_A": mode = "paused_B"
                    else: mode = "flicker"
                elif event.key == pygame.K_s:
                    show_split = not show_split
                elif event.key == pygame.K_h:
                    show_hud = not show_hud
                elif event.key == pygame.K_p:
                    pygame.image.save(screen, "preview_capture.png")
                    print("Saved preview_capture.png")

        if mode == "flicker":
            screen.blit(surf_A if frame_toggle == 0 else surf_B, (0, 0))
            frame_toggle ^= 1
        elif mode == "interlace":
            screen.blit(surf_interlace, (0, 0))
        elif mode == "paused_A":
            screen.blit(surf_A, (0, 0))
        else:
            screen.blit(surf_B, (0, 0))

        if show_split and split_row > 0:
            sy = split_row * CELL_H * scale
            pygame.draw.line(screen, (255, 40, 40), (0, sy), (win_w, sy), 2)

        if show_hud:
            chars_str = " + ".join(str(c) for c in bank_counts)
            total_c = sum(bank_counts)
            hud_text = (
                f"Ramp: {ramp_name} {config.RAMP_COLORS} | Chars: {chars_str} / {total_c} | "
                f"Mode: {mode} ([I]nterlace [SPACE]Pause [S]plit [H]UD [P]NG)"
            )
            pygame.draw.rect(screen, (0, 0, 0), (0, 0, win_w, 22))
            txt_surf = font.render(hud_text, True, (230, 230, 230))
            screen.blit(txt_surf, (8, 3))

        pygame.display.set_caption(f"C64 Multicolor Preview - {ramp_name} ({mode})")
        pygame.display.flip()
        clock.tick(hz)

    pygame.quit()