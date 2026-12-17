"""Publish and fetch state/ as versioned GitHub Release assets (chunks <= 1.9 GB).

Raw GRIB (state/grib/) is excluded: it is kept locally for reprocessing but is too large,
and not derived state, to publish.

Usage: state_release.py download | upload [--keep N]
Needs GITHUB_TOKEN and GITHUB_REPOSITORY (set in Actions); locally pass --repo owner/name.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import tarfile
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "state"
CHUNK = 1_900_000_000
API = "https://api.github.com"


def _hdr():
    return {"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}", "Accept": "application/vnd.github+json"}


def _repo(a):
    return a.repo or os.environ.get("GITHUB_REPOSITORY")


def _state_releases(repo: str) -> list[dict]:
    """All state-* releases, newest first (paged; an API error raises instead of being iterated as data)."""
    rels, page = [], 1
    while True:
        r = requests.get(f"{API}/repos/{repo}/releases", headers=_hdr(), params={"per_page": 100, "page": page}, timeout=60)
        r.raise_for_status(); batch = r.json()
        rels += batch
        if len(batch) < 100:
            break
        page += 1
    return sorted([x for x in rels if x["tag_name"].startswith("state-")], key=lambda x: x["tag_name"], reverse=True)


def pack() -> list[Path]:
    out = ROOT / "state_pack"; out.mkdir(exist_ok=True)
    tar = out / "state.tar"
    with tarfile.open(tar, "w") as t:
        for p in sorted(STATE.rglob("*")):
            if (p.is_file() and p.name != "README.md" and "requests.json" not in p.name
                    and "grib" not in p.relative_to(STATE).parts):
                t.add(p, arcname=str(p.relative_to(STATE)))
    for stale in out.glob("state.tar.[0-9]*"):
        stale.unlink()
    parts, sums, size = [], {}, tar.stat().st_size
    with open(tar, "rb") as fh:
        for i in range(max(1, -(-size // CHUNK))):
            # copy in 8 MB blocks and hash on the way, so a 1.9 GB part is never held in memory
            part, h, left = out / f"state.tar.{i:03d}", hashlib.sha256(), CHUNK
            with open(part, "wb") as po:
                while left and (buf := fh.read(min(8 << 20, left))):
                    po.write(buf); h.update(buf); left -= len(buf)
            parts.append(part); sums[part.name] = h.hexdigest()
    tar.unlink()
    manifest = {"created": dt.datetime.now(dt.timezone.utc).isoformat(), "parts": [p.name for p in parts], "sha256": sums}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return parts + [out / "manifest.json"]


def upload(a):
    repo = _repo(a)
    tag = "state-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    r = requests.post(f"{API}/repos/{repo}/releases", headers=_hdr(), json={"tag_name": tag, "name": tag, "prerelease": True,
                      "body": "dokayuki state snapshot (weekly truth, member index values, observed predictors)."}, timeout=60)
    r.raise_for_status(); rel = r.json()
    for f in pack():
        with open(f, "rb") as fh:
            up = requests.post(rel["upload_url"].split("{")[0], params={"name": f.name}, headers={**_hdr(), "Content-Type": "application/octet-stream"}, data=fh, timeout=3600)
            up.raise_for_status()
    for old in _state_releases(repo)[a.keep:]:
        requests.delete(f"{API}/repos/{repo}/releases/{old['id']}", headers=_hdr(), timeout=60)
        requests.delete(f"{API}/repos/{repo}/git/refs/tags/{old['tag_name']}", headers=_hdr(), timeout=60)
    print("uploaded", tag)


def download(a):
    repo = _repo(a)
    state_rels = _state_releases(repo)
    if not state_rels:
        print("no state release yet; starting from an empty state/"); STATE.mkdir(exist_ok=True); return
    rel = state_rels[0]; out = ROOT / "state_pack"; out.mkdir(exist_ok=True)
    assets = {x["name"]: x for x in rel["assets"]}
    mr = requests.get(assets["manifest.json"]["url"], headers={**_hdr(), "Accept": "application/octet-stream"}, timeout=60)
    mr.raise_for_status(); manifest = mr.json()
    with open(out / "state.tar", "wb") as tar:
        for name in manifest["parts"]:
            # stream each part (up to 1.9 GB) straight to disk instead of holding it in memory
            h = hashlib.sha256()
            with requests.get(assets[name]["url"], headers={**_hdr(), "Accept": "application/octet-stream"}, timeout=3600, stream=True) as r:
                r.raise_for_status()
                for buf in r.iter_content(chunk_size=8 << 20):
                    h.update(buf); tar.write(buf)
            if h.hexdigest() != manifest["sha256"][name]:
                raise RuntimeError(f"checksum mismatch {name}")
    STATE.mkdir(exist_ok=True)
    with tarfile.open(out / "state.tar") as t:
        t.extractall(STATE, filter="data")
    print("downloaded", rel["tag_name"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["download", "upload"]); p.add_argument("--keep", type=int, default=5); p.add_argument("--repo")
    a = p.parse_args(); (download if a.cmd == "download" else upload)(a)
