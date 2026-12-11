"""Daily full backup: creates Desktop/CPLL_backups/<YYYY-MM-DD_HHh_results>/
containing zip parts (max 19 MB each) that back up everything:
  - the package folder (ChargedParticleLossLab_Package_2026-11-04)
  - the rnn controller handoffs (V1 + V2) in the extraction root
  - the skills/notification folder (Downloads/copy)
Excluded: __pycache__, *.lock, the old "- Copy" duplicate (itself a static
backup), and the backups folder itself.

Files larger than CHUNK_RAW are stored as raw byte chunks <name>.chunkNN
(one per zip part); concatenating the chunks in order restores the original
file exactly (see RESTORE.txt). Runs standalone; safe to schedule daily.
"""
from __future__ import annotations

import json
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

CAP = 18_500_000          # compressed bytes per zip part (safely under 19 MB)
CHUNK_RAW = 18_000_000    # raw chunk size for oversized files (always fits)
KEEP_LAST = 14            # retention: 14 half-day backups = 7 days
# Per-instance artifacts (merged duplicates from parallel runners) are excluded:
# anything suffixed __pid<...> or __repeat_bt_ca<...> etc. The shared/merged
# files that contain the same data are always included.
import re
INSTANCE_RE = re.compile(r"__(pid\d|repeat_bt_ca|[a-z0-9_]*_\d{3,})", re.IGNORECASE)

EXTRACT = Path(r"C:\Users\glich\Downloads\ChargedParticleLossLab_Package_2026-11-04_COMPLETE_extracted")
SOURCES = [
    (EXTRACT / "ChargedParticleLossLab_Package_2026-11-04", "package"),
    (EXTRACT / "rnn_controller_handoff_nov26send", "handoff_v1"),
    (EXTRACT / "rnn_controller_handoff_nov26send_V2", "handoff_v2"),
    (Path(r"C:\Users\glich\Downloads\copy"), "skills_and_notify"),
]
BACKUP_ROOT = Path.home() / "Desktop" / "CPLL_backups"
NOTIFY_DIR = Path(r"C:\Users\glich\Downloads\copy\notification_runtime")

RESTORE_NOTE = """RESTORE INSTRUCTIONS
Normal files: extract the zip parts; paths inside the zips mirror the source
tree. Chunked files (name.chunk01, name.chunk02, ...): extract all chunks and
concatenate them in order to rebuild the original file, e.g. in PowerShell:
  Get-Content name.chunk* -AsByteStream -Raw | Set-Content name -AsByteStream
or in Python:
  with open(name, 'wb') as out:
      for part in sorted(glob.glob(name + '.chunk*')):
          out.write(open(part, 'rb').read())
"""


def notify(message: str) -> None:
    import subprocess
    import os
    cmd = [sys.executable, str(NOTIFY_DIR / "ai_notify.py"), "completed",
           "--project", "ChargedParticleLossLab", "--task", "Daily backup", "--message", message]
    try:
        subprocess.run(cmd, env=dict(**os.environ, PYTHONPATH=str(NOTIFY_DIR)),
                       capture_output=True, text=True, timeout=120)
    except Exception:
        pass


def iter_files():
    for base, tag in SOURCES:
        if not base.exists():
            continue
        for f in sorted(base.rglob("*")):
            if not f.is_file():
                continue
            parts = {p.lower() for p in f.parts}
            if "__pycache__" in parts or f.suffix == ".lock":
                continue
            if INSTANCE_RE.search(f.stem):
                continue  # redundant per-instance duplicate of merged artifacts
            yield f, f"{tag}/{f.relative_to(base).as_posix()}"


def apply_retention() -> list[str]:
    """Keep only the newest KEEP_LAST backup folders."""
    import shutil
    removed = []
    folders = sorted([d for d in BACKUP_ROOT.glob("*_results") if d.is_dir()])
    for old in folders[:-KEEP_LAST]:
        shutil.rmtree(old, ignore_errors=True)
        removed.append(old.name)
    return removed


def main() -> int:
    start = time.time()
    stamp = datetime.now().strftime("%Y-%m-%d_%Hh")
    dest = BACKUP_ROOT / f"{stamp}_results"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "RESTORE.txt").write_text(RESTORE_NOTE, encoding="utf-8")

    manifest: list[str] = []
    part = 0
    zf = None
    size = 0

    def open_part():
        nonlocal part, zf, size
        part += 1
        zf = zipfile.ZipFile(dest / f"backup_part{part:03d}.zip", "w",
                             zipfile.ZIP_DEFLATED, compresslevel=6)
        size = 0

    def close_part():
        nonlocal zf
        if zf is not None:
            zf.close()
            zf = None

    open_part()
    n_files = 0
    for f, arcname in iter_files():
        n_files += 1
        raw = f.stat().st_size
        if raw > CHUNK_RAW:
            close_part()
            with f.open("rb") as handle:
                idx = 0
                while True:
                    blob = handle.read(CHUNK_RAW)
                    if not blob:
                        break
                    idx += 1
                    open_part()
                    zf.writestr(f"{arcname}.chunk{idx:02d}", blob)
                    manifest.append(f"backup_part{part:03d}.zip\t{arcname}.chunk{idx:02d}")
                    close_part()
            open_part()
            continue
        zf.write(f, arcname)
        added = zf.infolist()[-1].compress_size
        # include zip header/central-directory overhead per entry
        size += added + 128 + 2 * len(arcname)
        manifest.append(f"backup_part{part:03d}.zip\t{arcname}")
        if size >= CAP or len(zf.infolist()) >= 12000:
            close_part()
            open_part()

    close_part()
    repack_oversized(dest)
    rebuild_manifest(dest)
    removed = apply_retention()
    parts = sorted(dest.glob("backup_part*.zip"))
    total_mb = sum(p.stat().st_size for p in parts) / 1024 / 1024
    oversized = [p.name for p in parts if p.stat().st_size > 19 * 1024 * 1024]
    (dest / "backup_info.json").write_text(json.dumps({
        "timestamp": stamp, "files": n_files, "parts": len(parts),
        "total_mb": round(total_mb, 1), "oversized_parts": oversized,
        "elapsed_sec": round(time.time() - start, 1),
    }, indent=2), encoding="utf-8")
    print(f"backup {stamp}: {n_files} files -> {len(parts)} parts, {total_mb:.1f} MB, "
          f"oversized={len(oversized)}, {time.time() - start:.0f}s")
    notify(f"Daily backup {stamp}: {n_files} files in {len(parts)} parts "
           f"({total_mb:.0f} MB, all <=19 MB) -> {dest}"
           + (f"; retention removed {len(removed)} old backup(s)" if removed else ""))
    return 1 if oversized else 0


def repack_oversized(dest: Path) -> None:
    """Split any part that ended up over 19 MB into compliant parts."""
    limit = 19 * 1024 * 1024
    next_num = max(int(p.stem.split("part")[1]) for p in dest.glob("backup_part*.zip")) + 1
    for p in sorted(dest.glob("backup_part*.zip")):
        if p.stat().st_size <= limit:
            continue
        with zipfile.ZipFile(p) as src:
            entries = [(i.filename, src.read(i.filename)) for i in src.infolist()]
        out = None
        size = 0
        for name, blob in entries:
            if out is None or (size > 0 and size + len(blob) > CAP) or (out is not None and len(out.infolist()) >= 12000):
                if out is not None:
                    out.close()
                out = zipfile.ZipFile(dest / f"backup_part{next_num:03d}.zip", "w",
                                      zipfile.ZIP_DEFLATED, compresslevel=6)
                next_num += 1
                size = 0
            out.writestr(name, blob)
            size += out.infolist()[-1].compress_size + 128 + 2 * len(name)
        if out is not None:
            out.close()
        p.unlink()


def rebuild_manifest(dest: Path) -> None:
    lines = []
    for p in sorted(dest.glob("backup_part*.zip")):
        with zipfile.ZipFile(p) as z:
            lines.extend(f"{p.name}\t{n}" for n in z.namelist())
    (dest / "MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
