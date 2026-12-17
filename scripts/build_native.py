"""Сборка автономных нативных библиотек детекторов для x86_64 и aarch64 без внешних зависимостей."""

from __future__ import annotations

import shutil
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "native" / "megann.c"
CORE = ROOT / "custom_components" / "mega_home" / "core"

CFLAGS = (
    "-O3",
    "-fno-math-errno",
    "-fno-trapping-math",
    "-ffast-math",
    "-ffreestanding",
    "-fno-builtin",
    "-fno-strict-aliasing",
    "-fno-tree-loop-distribute-patterns",
    "-fno-asynchronous-unwind-tables",
    "-fno-unwind-tables",
    "-fno-plt",
    "-nostdlib",
    "-fPIC",
    "-shared",
    "-Wl,-s",
    "-Wall",
    "-Wextra",
    "-Wcast-align=strict",
    "-Wshadow",
    "-Werror",
)

TARGETS = (
    ("x86_64", "gcc", ("-march=x86-64",), 62, CORE / "_megann_x86_64.so"),
    ("aarch64", "aarch64-linux-gnu-gcc", ("-mcpu=cortex-a53",), 183, CORE / "_megann_aarch64.so"),
)


def inspect_elf64(path: Path) -> tuple[int, list[str], list[str]]:
    data = path.read_bytes()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError(f"{path.name}: не ELF64 LSB")
    e_machine = struct.unpack_from("<H", data, 18)[0]
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum = struct.unpack_from("<HH", data, 58)
    sections = []
    for idx in range(e_shnum):
        off = e_shoff + idx * e_shentsize
        sh_name, sh_type, _, _, sh_offset, sh_size, sh_link, _, _, sh_entsize = struct.unpack_from("<IIQQQQIIQQ", data, off)
        sections.append((sh_name, sh_type, sh_offset, sh_size, sh_link, sh_entsize))

    needed: list[str] = []
    undef: list[str] = []
    for _, sh_type, sh_offset, sh_size, sh_link, sh_entsize in sections:
        if sh_type == 6:  # SHT_DYNAMIC
            str_off, str_sz = sections[sh_link][2], sections[sh_link][3]
            strtab = data[str_off : str_off + str_sz]
            step = sh_entsize or 16
            for pos in range(sh_offset, sh_offset + sh_size, step):
                d_tag, d_val = struct.unpack_from("<qQ", data, pos)
                if d_tag == 0:
                    break
                if d_tag == 1:
                    end = strtab.find(b"\x00", d_val)
                    needed.append(strtab[d_val : None if end < 0 else end].decode("utf-8", "replace"))
        elif sh_type == 11:  # SHT_DYNSYM
            str_off, str_sz = sections[sh_link][2], sections[sh_link][3]
            strtab = data[str_off : str_off + str_sz]
            step = sh_entsize or 24
            for pos in range(sh_offset, sh_offset + sh_size, step):
                st_name, _, _, st_shndx, _, _ = struct.unpack_from("<IBBHQQ", data, pos)
                if st_name and st_shndx == 0:
                    end = strtab.find(b"\x00", st_name)
                    name = strtab[st_name : None if end < 0 else end].decode("utf-8", "replace")
                    if name:
                        undef.append(name)
    return e_machine, needed, undef


def main() -> None:
    for arch, cc, extra, expected_machine, out in TARGETS:
        if not shutil.which(cc):
            raise SystemExit(f"Компилятор не найден: {cc}")
        cmd = [cc, *CFLAGS, *extra, str(SRC), "-o", str(out)]
        subprocess.run(cmd, check=True)
        machine, needed, undef = inspect_elf64(out)
        if machine != expected_machine:
            raise SystemExit(f"{out.name}: e_machine={machine}, ожидалось {expected_machine}")
        if needed or undef:
            raise SystemExit(f"{out.name}: внешние зависимости needed={needed}, undef={undef}")
        print(f"{arch}: {out} ({out.stat().st_size} Б, 0 зависимостей)")


if __name__ == "__main__":
    main()
