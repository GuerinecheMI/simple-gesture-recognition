"""
pio_pictures.py - PlatformIO build step for sim_test (see platformio.ini), nothing to run by hand.

Puts the pictures of firmware/sim_test/pictures.bin.gz behind the firmware, where sim_test reads them from flash.
"""
import gzip
from pathlib import Path

Import("env")      # noqa: F821  (provided by PlatformIO)

FRAMES_ADDR = 0x400000      # as in sim_test.ino
packed = Path(env.subst("$PROJECT_DIR")) / "firmware/sim_test/pictures.bin.gz"
out = Path(env.subst("$BUILD_DIR")) / "pictures.bin"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_bytes(gzip.decompress(packed.read_bytes()))
env.Append(FLASH_EXTRA_IMAGES=[(hex(FRAMES_ADDR), str(out))])      # "Upload" writes them too
env.Depends("$BUILD_DIR/firmware.bin", str(packed))
