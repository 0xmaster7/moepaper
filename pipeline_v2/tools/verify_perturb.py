"""Static check that the evasion edits leave the program the loader runs unchanged.
Run on the EC2 box only (it reads the malware samples). Files are parsed in memory with pefile;
nothing is executed and nothing is written to disk.

    python tools/verify_perturb.py                  # all samples in v2/evasion/manifest.parquet
    python tools/verify_perturb.py --n 50           # quick check

For every sampled test malware and every kind in common/perturb.py, the edited file is rebuilt exactly
as the extraction worker built it (same seed, same benign donors) and compared with the original:

  parse        pefile parses the edited file and reports no warning that the original did not have
  loader       entry point, image base, subsystem, DLL characteristics, alignments unchanged
  sections     every original section header (address, sizes, file offset, characteristics) and its
               raw bytes unchanged
  directories  all 16 data directories (imports, exports, resources, relocations, TLS, ...) unchanged
  imports      the parsed import table (DLL and function names) is identical
  mapped       the memory image the loader builds is byte-identical to the original's over every
               original section (headers excluded: they hold the fields the header edit changes)
  new_section  (section, combo) the added section is non-executable, lies past the original image,
               and no data directory points into it
  overlay      (overlay, combo) the appended bytes start after the last section's raw data
  signed       the original carries an Authenticode signature (appending bytes invalidates it; Windows
               still runs unsigned user-mode programs, but this is reported separately)

Writes results/perturb_verification.md and .json.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pefile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import perturb, s3io                            # noqa: E402
from common.config import load_config                       # noqa: E402

LOADER = [("OPTIONAL_HEADER", "AddressOfEntryPoint"), ("OPTIONAL_HEADER", "ImageBase"),
          ("OPTIONAL_HEADER", "Subsystem"), ("OPTIONAL_HEADER", "DllCharacteristics"),
          ("OPTIONAL_HEADER", "SectionAlignment"), ("OPTIONAL_HEADER", "FileAlignment"),
          ("FILE_HEADER", "Machine"), ("FILE_HEADER", "Characteristics")]
EXEC = 0x20000000 | 0x00000020                               # MEM_EXECUTE | CNT_CODE


def sec_tuple(s):
    return (s.VirtualAddress, s.Misc_VirtualSize, s.SizeOfRawData, s.PointerToRawData, s.Characteristics)


def imports(pe):
    pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
    return [(e.dll, tuple((i.name, i.ordinal) for i in e.imports)) for e in getattr(pe, "DIRECTORY_ENTRY_IMPORT", [])]


def check(orig, new, kind, pe0, imp0, warn0, mapped0, donor=b"", seed=""):
    r = {}
    try:
        pe1 = pefile.PE(data=new, fast_load=True)
    except pefile.PEFormatError:
        return {"parse": False}
    r["parse"] = len(set(pe1.get_warnings()) - warn0) == 0
    r["loader"] = all(getattr(getattr(pe0, a), b) == getattr(getattr(pe1, a), b) for a, b in LOADER)
    n0 = len(pe0.sections)
    r["sections"] = len(pe1.sections) >= n0 and all(
        sec_tuple(a) == sec_tuple(b) and orig[a.PointerToRawData:a.PointerToRawData + a.SizeOfRawData]
        == new[b.PointerToRawData:b.PointerToRawData + b.SizeOfRawData]
        for a, b in zip(pe0.sections, pe1.sections[:n0]))
    d0 = [(d.VirtualAddress, d.Size) for d in pe0.OPTIONAL_HEADER.DATA_DIRECTORY]
    d1 = [(d.VirtualAddress, d.Size) for d in pe1.OPTIONAL_HEADER.DATA_DIRECTORY]
    r["directories"] = d0 == d1
    r["imports"] = imports(pe1) == imp0
    if mapped0 is not None:
        m1 = pe1.get_memory_mapped_image()
        def region(img, s):
            n = max(s.Misc_VirtualSize, s.SizeOfRawData)
            chunk = img[s.VirtualAddress:s.VirtualAddress + n]
            return chunk + bytes(n - len(chunk))      # the loader zero-fills past the raw data
        r["mapped"] = all(region(mapped0, s) == region(m1, s) for s in pe0.sections)
    if kind in ("section", "combo"):
        new_secs = pe1.sections[n0:]
        end0 = pe0.OPTIONAL_HEADER.SizeOfImage
        r["new_section"] = len(new_secs) == 1 and not (new_secs[0].Characteristics & EXEC) and \
            new_secs[0].VirtualAddress >= end0 and \
            not any(va and new_secs[0].VirtualAddress <= va < new_secs[0].VirtualAddress + new_secs[0].Misc_VirtualSize
                    for va, _ in d1)
    if kind in ("overlay", "combo"):
        last = max((s.PointerToRawData + s.SizeOfRawData for s in pe1.sections),
                   default=pe1.OPTIONAL_HEADER.SizeOfHeaders)
        base = len(orig) if kind == "overlay" else len(perturb.add_section(perturb.edit_header(orig, seed), donor, seed))
        r["overlay"] = len(new) > base and last <= base
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    region = cfg["s3"]["region"]
    man = s3io.read_parquet(cfg["s3"]["bucket"], "v2/evasion/manifest.parquet", region).to_pandas()
    rows = man[man.perturb == "none"].sort_values("sha256")
    if args.n:
        rows = rows.head(args.n)
    donor = b"".join(s3io.get_bytes(u, region) for u in rows.iloc[0]["donor_uris"].split(","))

    stats = defaultdict(Counter)            # kind -> check -> passes
    n_kind = Counter()
    fails = defaultdict(list)
    signed = 0
    no_sections = 0
    truncated, trunc_sha = 0, []
    for i, row in enumerate(rows.to_dict("records")):
        orig = s3io.get_sample_bytes(row, region)
        try:
            pe0 = pefile.PE(data=orig, fast_load=True)
        except pefile.PEFormatError:
            continue
        no_sections += int(len(pe0.sections) == 0)
        is_trunc = any(s.SizeOfRawData and s.PointerToRawData + s.SizeOfRawData > len(orig) for s in pe0.sections)
        truncated += int(is_trunc)
        if is_trunc:
            trunc_sha.append(row["sha256"])
        warn0 = set(pe0.get_warnings())
        imp0 = imports(pe0)
        try:
            mapped0 = pe0.get_memory_mapped_image()
        except Exception:  # noqa: BLE001
            mapped0 = None
        sec_dir = pe0.OPTIONAL_HEADER.DATA_DIRECTORY[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_SECURITY"]]
        signed += int(sec_dir.Size > 0)
        for kind in perturb.KINDS[1:]:
            try:
                new = perturb.apply(orig, kind, donor, row["sha256"])
            except perturb.PerturbError:
                stats[kind]["not applicable"] += 1
                continue
            n_kind[kind] += 1
            try:
                res = check(orig, new, kind, pe0, imp0, warn0, mapped0, donor, row["sha256"])
            except Exception as e:  # noqa: BLE001 - one odd file must not stop the run
                stats[kind]["check error"] += 1
                fails[f"{kind}:check error ({type(e).__name__})"].append(row["sha256"])
                continue
            for c, ok in res.items():
                stats[kind][c] += int(ok)
                if not ok:
                    fails[f"{kind}:{c}"].append(row["sha256"])
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(rows)}", flush=True)

    checks = ["parse", "loader", "sections", "directories", "imports", "mapped", "new_section", "overlay"]
    lines = [f"Static verification of the evasion edits on {len(rows)} sampled test malware "
             f"({signed} carry an Authenticode signature, which appended bytes invalidate).\n",
             "| Kind | applied | not applicable | " + " | ".join(checks) + " |", "|---" * (3 + len(checks)) + "|"]
    for k in perturb.KINDS[1:]:
        cells = [f"{stats[k][c]}/{n_kind[k]}" if (c not in ("new_section", "overlay") or
                                                   (c == "new_section" and k in ("section", "combo")) or
                                                   (c == "overlay" and k in ("overlay", "combo"))) else "-"
                 for c in checks]
        lines.append(f"| {k} | {n_kind[k]} | {stats[k]['not applicable']} | " + " | ".join(cells) + " |")
    lines.append(f"\nTruncated originals (a section's raw data runs past the end of the file): {truncated}; "
                 "appended bytes land inside such a section, so these fail by construction.")
    lines.append("Failures among non-truncated files: " + json.dumps(
        {k: sum(1 for h in v if h not in set(trunc_sha)) for k, v in fails.items()}))
    lines.append("\nFiles with no sections in their header: " + str(no_sections) +
                 "; checks that raised an error: " + json.dumps({k: stats[k]['check error'] for k in perturb.KINDS[1:]}))
    lines.append("\nFailures (first 5 hashes per check): " + json.dumps({k: v[:5] for k, v in fails.items()}))
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "perturb_verification.md").write_text("\n".join(lines) + "\n")
    (out / "perturb_verification.json").write_text(json.dumps(
        {"n": len(rows), "signed": signed, "applied": n_kind, "stats": stats,
         "fails": {k: len(v) for k, v in fails.items()}}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
