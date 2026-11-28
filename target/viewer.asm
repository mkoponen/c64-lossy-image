// ============================================================================
// C64 Dual-Charset Flicker / Split-Bank Viewer (Cycle-Accurate Raster Sync)
// Compatible with KickAssembler v5.x and kickass-exporter.py
// ============================================================================

#import "img_data.asm"

* = $0801 "Basic Upstart"
BasicUpstart2(start)

* = $0810 "Main Code"
start:
        sei                     // Disable interrupts during setup

        // Bank out BASIC and KERNAL ROMs ($35 -> I/O visible at $D000-$DFFF)
        lda #$35
        sta $01

        // Disable CIA1 and CIA2 timer interrupts
        lda #$7f
        sta $dc0d
        sta $dd0d
        lda $dc0d
        lda $dd0d

        // Select VIC-II Bank (CIA2 $DD00 lower 2 bits are inverted)
        lda $dd00
        and #$fc
        ora #[3 - (VIC_BANK_BASE / $4000)]
        sta $dd00

        // Set Screen colors (Border + 3 Global Multicolor shades)
        lda #BORDER_COLOR
        sta $d020
        lda #BG_COLOR_0
        sta $d021
        lda #BG_COLOR_1
        sta $d022
        lda #BG_COLOR_2
        sta $d023

        // Enable 40-column Multicolor Character Mode
        lda #$1b                // Screen ON, 25 rows, vertical scroll = 3
        sta $d011
        lda #$18                // Multicolor ON (bit 4), 40 cols (bit 3)
        sta $d016

        // Copy Color RAM data (1000 bytes) to hardware Color RAM ($D800)
        lda #<color_data
        sta $fb
        lda #>color_data
        sta $fc
        lda #$00
        sta $fd
        lda #$d8
        sta $fe

        ldx #$04                // 4 * 256 = 1024 bytes (covers 1000 bytes safely)
        ldy #$00
copy_color_loop:
        lda ($fb),y
        sta ($fd),y
        iny
        bne copy_color_loop
        inc $fc
        inc $fe
        dex
        bne copy_color_loop

        // Initialize frame toggle (0 = Frame A, 1 = Frame B)
        lda #$00
        sta frame_toggle

        // Set initial $D018 for Top Bank
        lda #VIC_D018_TOP_A
        sta $d018

        // Setup Raster Interrupt at top of screen (line 40)
        lda #$01
        sta $d01a               // Enable VIC-II raster interrupt
        lda #<irq_top
        sta $fffe
        lda #>irq_top
        sta $ffff
        lda #40
        sta $d012
        lda $d011
        and #$7f                // Clear raster high bit (bit 7)
        sta $d011

        asl $d019               // Acknowledge any pending VIC interrupt
        cli                     // Enable interrupts

main_loop:
        jmp main_loop           // Idle loop (free CPU time for game/music)

// ============================================================================
// IRQ 1: Top of screen (Line 40) - Toggles Frame A / Frame B
// ============================================================================
irq_top:
        pha
        txa
        pha
        tya
        pha

        // Toggle frame between 0 (A) and 1 (B)
        lda frame_toggle
        eor #$01
        sta frame_toggle
        bne top_use_b

top_use_a:
        lda #VIC_D018_TOP_A
        sta $d018
        jmp top_setup_next

top_use_b:
        lda #VIC_D018_TOP_B
        sta $d018

top_setup_next:
.if (NUM_BANKS > 1) {
        // Chain to double-IRQ split handler at IRQ_SPLIT_TRIGGER_LINE
        lda #<irq_split_stage1
        sta $fffe
        lda #>irq_split_stage1
        sta $ffff
        lda #[IRQ_SPLIT_LINE - 1]
        sta $d012
        lda $d011
        and #$7f
        sta $d011
} else {
        // Single bank: stay on irq_top at line 40
        lda #40
        sta $d012
}

        asl $d019               // Acknowledge raster interrupt
        pla
        tay
        pla
        tax
        pla
        rti

// ============================================================================
// IRQ 2 (Stage 1): Double-IRQ Synchronization to eliminate jitter
// ============================================================================
irq_split_stage1:
        pha
        txa
        pha
        tya
        pha

        // Point IRQ vector to Stage 2 on the very next raster line
        lda #<irq_split_stage2
        sta $fffe
        lda #>irq_split_stage2
        sta $ffff
        inc $d012               // Trigger on IRQ_SPLIT_TRIGGER_LINE + 1
        asl $d019               // Acknowledge Stage 1 interrupt

        tsx                     // Save stack pointer so Stage 2 can discard this frame
        cli                     // Allow Stage 2 interrupt to fire during NOPs

        // NOP slide: Stage 2 will interrupt here with 0-1 cycle jitter
        nop
        nop
        nop
        nop
        nop
        nop
        nop
        nop
        nop
        nop
        nop
        nop

// ============================================================================
// IRQ 2 (Stage 2): Cycle-exact $D018 switch in right border (HBlank)
// ============================================================================
irq_split_stage2:
        txs                     // Restore stack pointer from Stage 1

        // Stabilize remaining 1-cycle jitter by checking $D012
        ldx $d012
        cpx $d012               // 3 cycles if equal, 4 if line just incremented
        beq stable_cycle
stable_cycle:

        // Preload bottom $D018 value into A before waiting for HBlank
.if (NUM_BANKS > 1) {
        lda frame_toggle
        bne bot_load_b
        lda #VIC_D018_BOT_A
        jmp bot_wait_hblank
bot_load_b:
        lda #VIC_D018_BOT_B
        nop                     // Equalize branch timing (3 cycles like jmp)
} else {
        lda #VIC_D018_TOP_A
}

bot_wait_hblank:
        // Wait until the end of the line just before the badline starts
        // (Adjust NOP count +/- 1 if needed for exact right-border placement)
        ldy #6
wait_loop:
        dey
        bne wait_loop           // 6 * 5 - 1 = 29 cycles
        nop
        nop
        nop

        sta $d018               // Switch charset cleanly in right border!

        // Re-arm IRQ 1 for top of next frame (Line 40)
        lda #<irq_top
        sta $fffe
        lda #>irq_top
        sta $ffff
        lda #40
        sta $d012
        lda $d011
        and #$7f
        sta $d011

        asl $d019               // Acknowledge Stage 2 interrupt
        pla
        tay
        pla
        tax
        pla
        rti

// ============================================================================
// Variables
// ============================================================================
frame_toggle:
        .byte $00
