#!/usr/bin/env python3
"""Install verified LitePert release files with Python 3.11+.

    python scripts/download_artifacts.py --output assets
    python scripts/download_artifacts.py --only core prepared features
    python scripts/download_artifacts.py --only k562 --archive-dir downloads

The default source is the public Hugging Face repository. No account is needed.
Archives are staged privately and removed after verification and installation.
Matching files are left untouched. A conflict stops installation before merging.
"""

import argparse
import hashlib
import http.client
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile

BASE_URL = "https://huggingface.co/Raynh945/LitePert/resolve/main/"
SHA256 = {
    "core": "0e2d388411793f4b265ef4ccd32168f46877d29dffb6b118673ec6c1513d2138",
    "prepared": "a26abaf5fe37debd63eddd2735e0aaee20852410ceb426b9dedbfea19a914c34",
    "features": "def13827d61b8750aa6a21b741336ac8d8a51e47fa00506f1a6e194fb713d76b",
    "k562": "14245e7101a3715050b2d977e2d337a87143ce81f93fab38de70a2f48b45b8b6",
    "mv": "a29478c9b688d89ca1eb0ae64c44cddd5dc2ed89e9b5fb7b0bba96d6dc0d169b",
}
BLOCK = 1024 * 1024
MAX_SIZE = 512 * BLOCK


class SecureRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise ValueError("Refusing a non-HTTPS download redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(name, work, archive_dir):
    filename = f"litepert-{name}.zip"
    if archive_dir is None:
        request = urllib.request.Request(BASE_URL + filename, headers={"User-Agent": "LitePert/1"})
        source = urllib.request.build_opener(SecureRedirect()).open(request, timeout=120)
    else:
        source = (archive_dir / filename).open("rb")
    path = work / filename
    digest = hashlib.sha256()
    with source, path.open("xb") as dest:
        while chunk := source.read(BLOCK):
            if dest.tell() + len(chunk) > MAX_SIZE:
                raise ValueError(f"Unexpected archive size for {filename}")
            digest.update(chunk)
            dest.write(chunk)
    if digest.hexdigest() != SHA256[name]:
        raise ValueError(f"SHA-256 mismatch for {filename}. Expected {SHA256[name]}")
    return path


def member_path(item, root):
    parts = item.orig_filename.split("/")
    if len(parts) < 2 or parts[0] != root or any(
        not re.fullmatch(r"[A-Za-z0-9_.-]+", p) or p.endswith(".")
        or re.fullmatch(r"(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?", p)
        for p in parts
    ):
        raise ValueError(f"Unexpected member path in the {root} archive")
    mode = item.external_attr >> 16
    if (stat.S_IFMT(mode) and not stat.S_ISREG(mode)) or item.flag_bits & 1:
        raise ValueError("Only regular, unencrypted archive entries are allowed")
    return Path(*parts)


def stage(name, archive, work, files):
    root = name if name in ("k562", "mv") else "transfer"
    with zipfile.ZipFile(archive) as z:
        if sum(i.file_size for i in z.infolist()) > MAX_SIZE:
            raise ValueError(f"Unexpected expanded archive size for {name}")
        for item in z.infolist():
            relative = member_path(item, root)
            key = relative.as_posix().casefold()
            if key in files:
                raise ValueError(f"Duplicate release path {relative}")
            # Keep archive names out of the temporary filesystem layout.
            src = work / f"file-{len(files)}"
            with z.open(item) as inp, src.open("xb") as dest:
                shutil.copyfileobj(inp, dest, BLOCK)
            files[key] = (relative, src)


def existing(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError(f"Refusing to follow a link or junction at {path}")
    return info


def check_directory(path, create=False):
    for parent in (*reversed(path.parents), path):
        info = existing(parent)
        if info is None:
            if create:
                parent.mkdir()
            else:
                return
        elif not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"Expected a directory at {parent}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def install(output, files):
    pending = []
    for relative, src in files.values():
        target = output / relative
        check_directory(target.parent)
        info = existing(target)
        if info is None:
            pending.append((src, target))
        elif (not stat.S_ISREG(info.st_mode) or info.st_size != src.stat().st_size
              or digest(target) != digest(src)):
            raise ValueError(f"Local file differs at {target}. Choose another --output directory.")
    for src, target in pending:
        check_directory(target.parent, create=True)
        # An exclusive link publishes the verified file without replacing any existing name.
        try:
            os.link(src, target)
        except FileExistsError:
            raise
        except OSError:
            # Some filesystems do not support hard links. Exclusive creation still protects edits.
            with src.open("rb") as inp, target.open("xb") as dest:
                shutil.copyfileobj(inp, dest, BLOCK)
    return len(pending)


def main():
    parser = argparse.ArgumentParser(description="Download and verify the public LitePert artifacts.")
    parser.add_argument("--output", type=Path, default=Path("assets"),
                        help="Destination directory (default: assets)")
    parser.add_argument("--only", nargs="+", choices=tuple(SHA256), default=list(SHA256),
                        help="One or more packages (default: all five)")
    parser.add_argument("--archive-dir", type=Path, help="Use existing ZIP files in this directory offline")
    args = parser.parse_args()
    output = args.output.expanduser().absolute()
    check_directory(output, create=True)
    files = {}
    with tempfile.TemporaryDirectory(dir=output, prefix=".litepert-") as tmp:
        work = Path(tmp)
        for name in dict.fromkeys(args.only):
            print(f"Checking litepert-{name}.zip", flush=True)
            archive = fetch(name, work, args.archive_dir)
            stage(name, archive, work, files)
            archive.unlink()
        count = install(output, files)
    print(f"Installed {count} files, kept {len(files) - count} matching files in {output}")


if __name__ == "__main__":
    if sys.version_info < (3, 11):
        sys.exit("Please use Python 3.11 or later.")
    try:
        main()
    except urllib.error.HTTPError as exc:
        sys.exit(f"Download failed with HTTP {exc.code}. Check the repository or use --archive-dir.")
    except (OSError, ValueError, http.client.HTTPException, zipfile.BadZipFile) as exc:
        sys.exit(f"Installation failed. {exc}")
