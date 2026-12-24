"""
pio_image.py - PlatformIO build step (see platformio.ini), nothing to run by hand.

Writes .pio/build/<env>/firmware.merged.bin after every build: bootloader, partition table and app in one file, for
offset 0. Wokwi and tools/simulate.py --pio start from it.
"""
from pathlib import Path

Import("env")      # noqa: F821  (provided by PlatformIO)


def merge(target, source, env):
    parts = [(int(str(a), 0), Path(env.subst(str(f)))) for a, f in env["FLASH_EXTRA_IMAGES"]]
    parts.append((int(env.subst("$ESP32_APP_OFFSET"), 0), Path(str(target[0]))))
    image = bytearray()
    for address, file in sorted(parts):
        if len(image) > address:
            raise SystemExit(f"{file.name} at {address:#x} would overwrite the part before it")
        image += b"\xff" * (address - len(image)) + file.read_bytes()
    out = Path(env.subst("$BUILD_DIR")) / "firmware.merged.bin"
    out.write_bytes(image)
    print(f"{out.name}: " + ", ".join(f"{f.name} at {a:#x}" for a, f in sorted(parts)))


# Must be loaded as a "post:" script: from a "pre:" one PlatformIO drops this whenever firmware.bin already exists
env.AddPostAction("$BUILD_DIR/firmware.bin", merge)
