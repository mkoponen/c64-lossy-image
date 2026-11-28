# c64-lossy-image
Prepare an image into C64 9-shade flickering multicolor character sets lossily and integrate them to KickAssembler.

## Usage

By default the program creates a grayscale image, but you can also have it use a known color ramp that goes from black to white through other hues. The supported names are: grey, blue, sepia, fire, green, purple, amber, ice, forest, cyber.

Example: --ramp=fire

You can also force it to include a plain tile of each color in the bitmap even if the image didn't contain one, so that you can manually improve the result afterwards in vchar64, and use those solid tiles. This is done with --force_solids_mode=1. If you also want to include the flickering solid colors for the same purpose, use the value 2. If you don't plan to customize the result, don't use this feature, it would just waste memory.

By default it expects img.png to exist in the root directory as the input, or you can give a relative or absolute path with --image_path=[path]

By default it creates 256 characters, fitting in one page. Using --total_chars=[num] you can decrease that number, leaving bytes for other things like music, or you can give a number between 257-512 in which case it creates two separate character maps, for switching between them using scanline interrupts. If the number is less than 512, it will leave unused space on the second map. Above 512 and two scanline interrupts per frame the software would be somewhat pointless, as you'd probably want to use bitmap mode instead, so this is not supported.

Simple example use case:

c64-lossy-image.exe prepare --image_path="examples/img.png" --ramp=grey

c64-lossy-image.exe export

This produces img_data.asm to add to your KickAssembler project.
