"""Static, functionality-preserving-by-construction PE perturbations for the
evasion-robustness experiment. Files are only modified as bytes and analysed
statically - nothing is ever executed.

kinds
  none     unchanged (control: re-extraction must reproduce the original features)
  overlay  append benign bytes after the end of the file. The Windows loader does
           not map the overlay; only programs that read their own overlay
           (installers, self-extractors) could notice.
  section  add a new, non-executable, initialised-data section holding benign
           bytes; nothing references it. SizeOfImage / NumberOfSections updated.
           Fails (and is reported) when the header has no room for one more
           section header.
  header   TimeDateStamp replaced, CheckSum zeroed, section names replaced with
           common compiler names (e.g. UPX0 -> .text), Rich header zeroed. The
           loader ignores all of these for user-mode executables (the checksum is
           checked only for drivers / some system DLLs).
  combo    header + section + overlay

Benign payload size = half the original file size, clipped to [64 KB, 2 MB].
Everything is deterministic given (sha256, kind).
"""
import hashlib
import struct

KINDS = ("none", "overlay", "section", "header", "combo")
BENIGN_NAMES = [b".text", b".rdata", b".data", b".pdata", b".rsrc", b".reloc", b".tls", b".idata", b".didat"]
MIN_PAYLOAD, MAX_PAYLOAD = 64 << 10, 2 << 20
SCN_INIT_DATA_READ = 0x00000040 | 0x40000000          # CNT_INITIALIZED_DATA | MEM_READ (not executable)


class PerturbError(Exception):
    pass


def _u16(b, o):
    return struct.unpack_from("<H", b, o)[0]


def _u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def _align(x, a):
    return (x + a - 1) // a * a if a else x


def parse(b):
    if len(b) < 0x40 or b[:2] != b"MZ":
        raise PerturbError("not MZ")
    e = _u32(b, 0x3C)
    if e + 24 > len(b) or b[e:e + 4] != b"PE\0\0":
        raise PerturbError("no PE signature")
    fh = e + 4
    n = _u16(b, fh + 2)
    oh = fh + 20
    sec_tab = oh + _u16(b, fh + 16)
    if sec_tab + 40 * n > len(b):
        raise PerturbError("truncated section table")
    secs = []
    for i in range(n):
        o = sec_tab + 40 * i
        vsize, va, rsize, rptr = struct.unpack_from("<IIII", b, o + 8)
        secs.append({"off": o, "name": bytes(b[o:o + 8]), "vsize": vsize, "va": va, "rsize": rsize, "rptr": rptr})
    return {"e": e, "fh": fh, "oh": oh, "n": n, "sec_tab": sec_tab, "secs": secs,
            "sect_align": _u32(b, oh + 32), "file_align": _u32(b, oh + 36), "size_of_headers": _u32(b, oh + 60)}


def payload(donor, size, seed):
    """`size` benign bytes cut from the donor stream at a seed-dependent offset."""
    if not donor:
        raise PerturbError("no donor bytes")
    start = int.from_bytes(hashlib.sha256(seed.encode()).digest()[:4], "little") % len(donor)
    reps = (start + size) // len(donor) + 1
    return (donor * reps)[start:start + size]


def payload_size(n):
    return int(min(max(n // 2, MIN_PAYLOAD), MAX_PAYLOAD))


def overlay(b, donor, seed):
    return bytes(b) + payload(donor, payload_size(len(b)), seed + "|overlay")


def add_section(b, donor, seed, name=b".rdata2"):
    info = parse(b)
    content = payload(donor, payload_size(len(b)), seed + "|section")
    fa, sa = info["file_align"] or 0x200, info["sect_align"] or 0x1000
    new_off = info["sec_tab"] + 40 * info["n"]
    first_raw = min([s["rptr"] for s in info["secs"] if s["rsize"] and s["rptr"]] + [info["size_of_headers"]])
    if new_off + 40 > min(info["size_of_headers"], first_raw):
        raise PerturbError("no room for another section header")
    if any(b[new_off:new_off + 40]):
        raise PerturbError("section-header slot is not empty (bound imports?)")
    raw_ptr = _align(len(b), fa)
    raw_size = _align(len(content), fa)
    va = _align(max([s["va"] + max(s["vsize"], s["rsize"]) for s in info["secs"]] + [info["size_of_headers"]]), sa)
    out = bytearray(b) + bytes(raw_ptr - len(b)) + content + bytes(raw_size - len(content))
    hdr = name.ljust(8, b"\0")[:8] + struct.pack("<IIIIIIHHI", len(content), va, raw_size, raw_ptr, 0, 0, 0, 0,
                                                 SCN_INIT_DATA_READ)
    out[new_off:new_off + 40] = hdr
    struct.pack_into("<H", out, info["fh"] + 2, info["n"] + 1)                            # NumberOfSections
    struct.pack_into("<I", out, info["oh"] + 56, _align(va + len(content), sa))          # SizeOfImage
    struct.pack_into("<I", out, info["oh"] + 8, (_u32(out, info["oh"] + 8) + raw_size) & 0xFFFFFFFF)  # SizeOfInitData
    return bytes(out)


def edit_header(b, seed):
    info = parse(b)
    out = bytearray(b)
    h = hashlib.sha256((seed + "|header").encode()).digest()
    struct.pack_into("<I", out, info["fh"] + 4, 1262304000 + int.from_bytes(h[:4], "little") % 315360000)  # 2010-2020
    struct.pack_into("<I", out, info["oh"] + 64, 0)                                       # CheckSum
    for i, s in enumerate(info["secs"]):
        out[s["off"]:s["off"] + 8] = BENIGN_NAMES[i % len(BENIGN_NAMES)].ljust(8, b"\0")
    rich = bytes(out[0x40:info["e"]]).find(b"Rich")
    if rich >= 0:                                                                          # zero the Rich header
        end = min(0x40 + rich + 8, info["e"])
        dans_start = 0x80 if info["e"] > 0x80 else 0x40
        out[dans_start:end] = bytes(end - dans_start)
    return bytes(out)


def apply(b, kind, donor, seed):
    """Return the perturbed bytes. Raises PerturbError if the kind cannot be applied."""
    if kind == "none":
        return bytes(b)
    if kind == "overlay":
        return overlay(b, donor, seed)
    if kind == "section":
        return add_section(b, donor, seed)
    if kind == "header":
        return edit_header(b, seed)
    if kind == "combo":
        return overlay(add_section(edit_header(b, seed), donor, seed), donor, seed)
    raise ValueError(kind)
