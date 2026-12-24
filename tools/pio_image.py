"""
pio_image.py - PlatformIO build step (see platformio.ini), nothing to run by hand.

Writes .pio/build/<env>/firmware.merged.bin after every build: bootloader, partition table and app in one file, for
offset 0. Wokwi and tools/simulate.py --pio start from it. sim_test also gets its pictures, which it reads from flash.
"""
import gzip
from pathlib import Path

Import("env")      # noqa: F821  (provided by PlatformIO)

FRAMES_ADDR = 0x400000      # as in sim_test.ino
BUILD = Path(env.subst("$BUILD_DIR"))
FIRMWARE = "$BUILD_DIR/firmware.bin"

if env["PIOENV"] == "sim_test":
    packed = Path(env.subst("$PROJECT_DIR")) / "firmware/sim_test/pictures.bin.gz"
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / "pictures.bin").write_bytes(gzip.decompress(packed.read_bytes()))
    env.Append(FLASH_EXTRA_IMAGES=[(hex(FRAMES_ADDR), str(BUILD / "pictures.bin"))])     # "Upload" writes them too
    env.Depends(FIRMWARE, str(packed))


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


env.AddPostAction(FIRMWARE, merge)
