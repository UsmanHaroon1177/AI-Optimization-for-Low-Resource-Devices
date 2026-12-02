"""Restore the lesion images behind .bench/labels/*_clean.csv after data/raw/ was deleted (2026-10-12, no backup).

Each image is fetched from its public source, staged under data/raw_downloads/<source>/, checked against the dHash and
pHash stored for it by the label audit (.bench/labels/embeddings.npz, row-aligned with .bench/labels/index.csv), and
only then copied to the exact path the split CSVs use (data/raw/...). Remote zips are read with HTTP range requests,
so only the needed members are downloaded, not whole archives.

usage (from the repo root, isolated mode so nothing is imported from the data folders):
    skinSense\\Scripts\\python.exe -I data\\restore_raw.py download SCIN|SkinDisNet|DermaCon-IN|SkinDiseaseImage|DermNet|all
    skinSense\\Scripts\\python.exe -I data\\restore_raw.py verify

The two Kaggle sources need an API token at %USERPROFILE%\\.kaggle\\kaggle.json (or KAGGLE_USERNAME / KAGGLE_KEY).
"""
import concurrent.futures as cf
import csv
import io
import json
import os
import posixpath
import shutil
import sys
import threading
import time
import zipfile

import cv2
import numpy as np
import requests
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = os.path.join(ROOT, "notebooks")  # CSV paths are relative to notebooks/
LABELS = os.path.join(ROOT, ".bench", "labels")
STAGE = os.path.join(ROOT, "data", "raw_downloads")
IMG_EXT = (".jpg", ".jpeg", ".png")
SPLITS = ("train", "val", "test")
# The label audit's "exact" duplicate tier (embed.py / labels_findings.md): dHash <= 4 and pHash <= 8 bits apart.
DH_TOL, PH_TOL = 4, 8

SCIN_BUCKET = "https://storage.googleapis.com/dx-scin-public-data/dataset"
MENDELEY_SKINDISNET = ("https://data.mendeley.com/public-files/datasets/yj3md44hxg/files/"
                       "ec865f3f-59d9-47b8-b715-4fe11edd3c83/file_downloaded")  # SkinDisNet.zip, Preprocessed/<CODE>/
DATAVERSE = "https://dataverse.harvard.edu/api/access/datafile/"
DERMACON_ZIPS = {11377389: "Dataset0/DATASET_0", 11377566: "Dataset1/DATASET_1"}  # DATASET_0.zip, DATASET_1.zip
DERMACON_META = {13321639: "Skin_Metadata.csv", 13321637: "train_split.csv", 13321638: "test_split.csv"}
KAGGLE = {"SkinDiseaseImage": "ismailpromus/skin-diseases-image-dataset", "DermNet": "shubhamgoel27/dermnet"}


def log(*a):
    print(*a, flush=True)


# ── Hashes: identical to .bench/labels/embed.py (draft decode at 600 px, grey, INTER_AREA) ─────────────────────────
def image_hashes(path):
    im = Image.open(path)
    im.draft("RGB", (600, 600))
    g = np.asarray(im.convert("RGB").convert("L"))
    d = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    dh = np.packbits((d[:, 1:] > d[:, :-1]).flatten())
    p = cv2.dct(cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].flatten()
    ph = np.packbits(p > np.median(p[1:]))
    return dh, ph


def hamming(a, b):
    return int(np.unpackbits(np.bitwise_xor(a, b)).sum())


# ── What we need ──────────────────────────────────────────────────────────────────────────────────────────────────
def load_targets():
    """Every index.csv row of the five public sources, with its stored hashes and the clean splits it belongs to."""
    store = np.load(os.path.join(LABELS, "embeddings.npz"))
    clean = {}
    for s in SPLITS:
        with open(os.path.join(LABELS, f"{s}_clean.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                clean.setdefault(r["image_path"], []).append(s)
    targets, seen = [], set()
    with open(os.path.join(LABELS, "index.csv"), encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if r["image_path"] in seen:  # index.csv lists one SCIN image twice (split + augmented extras)
                continue
            seen.add(r["image_path"])
            rel = r["image_path"].replace("\\", "/")
            parts = rel.split("/")
            if len(parts) < 5 or parts[1] != "data" or parts[2] != "raw":
                continue
            src = parts[3]
            if src not in ("SCIN", "SkinDisNet", "DermaCon-IN", "SkinDiseaseImage", "DermNet"):
                continue
            targets.append({
                "csv_path": r["image_path"], "source": src, "sub": "/".join(parts[4:]),
                "dest": os.path.normpath(os.path.join(NB, rel)), "dhash": store["dhash"][i], "phash": store["phash"][i],
                "hash_ok": bool(store["ok"][i]), "clean": clean.get(r["image_path"], []), "label": r["unified_label"],
            })
    return targets


# ── Remote zip reading with HTTP range requests ───────────────────────────────────────────────────────────────────
class HttpRangeFile(io.RawIOBase):
    def __init__(self, url, session):
        self.s = session
        r = self.s.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=60, stream=True)
        r.close()
        if r.status_code != 206:
            raise IOError(f"server does not support range requests (HTTP {r.status_code})")
        self.url = r.url  # final (signed) URL after redirects
        self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        for attempt in range(6):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"}, timeout=120)
                if r.status_code == 206:
                    data = r.content
                    b[:len(data)] = data
                    self.pos += len(data)
                    return len(data)
                raise IOError(f"HTTP {r.status_code}")
            except Exception as e:  # noqa: BLE001 - network hiccups: retry with backoff
                if attempt == 5:
                    raise
                time.sleep(2 ** attempt)
        return 0


def safe_member(name):
    """Reject absolute paths and '..' so a hostile archive cannot write outside the staging folder."""
    n = name.replace("\\", "/")
    return not (n.startswith("/") or ":" in n.split("/")[0] or ".." in n.split("/"))


def remote_zip_extract(url, dest, want, session_factory, threads=6):
    """Extract the members for which want(name) is true from a remote zip into dest, keeping archive paths."""
    s = session_factory()
    names = [n for n in zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url, s), 1 << 20)).namelist()
             if not n.endswith("/") and safe_member(n) and want(n)]
    todo = [n for n in names if not os.path.exists(os.path.join(dest, *n.split("/")))]
    log(f"  {len(names)} wanted members, {len(todo)} still to fetch")
    done, lock = [0], threading.Lock()

    def work(chunk):
        zf = zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url, session_factory()), 1 << 20))
        for n in chunk:
            out = os.path.join(dest, *n.split("/"))
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with zf.open(n) as src, open(out + ".part", "wb") as fo:
                shutil.copyfileobj(src, fo)
            os.replace(out + ".part", out)
            with lock:
                done[0] += 1
                if done[0] % 200 == 0:
                    log(f"  {done[0]}/{len(todo)}")

    if todo:
        chunks = [todo[i::threads] for i in range(threads)]
        with cf.ThreadPoolExecutor(threads) as ex:
            for f in [ex.submit(work, c) for c in chunks if c]:
                f.result()
    return names


# ── Sources ───────────────────────────────────────────────────────────────────────────────────────────────────────
def plain_session():
    s = requests.Session()
    s.headers["User-Agent"] = "dataset-restore/1.0"
    return s


def download_file(url, out, session):
    if os.path.exists(out):
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for attempt in range(5):
        try:
            with session.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(out + ".part", "wb") as fo:
                    for chunk in r.iter_content(1 << 20):
                        fo.write(chunk)
            os.replace(out + ".part", out)
            return
        except Exception:  # noqa: BLE001
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def stage_scin(targets):
    s = plain_session()
    for name in ("scin_cases.csv", "scin_labels.csv"):
        download_file(f"{SCIN_BUCKET}/{name}", os.path.join(ROOT, "data", "raw", "SCIN", name), s)
    names = sorted({posixpath.basename(t["sub"]) for t in targets})
    log(f"  {len(names)} SCIN images")

    def one(n):
        download_file(f"{SCIN_BUCKET}/images/{n}", os.path.join(STAGE, "SCIN", "images", n), plain_session())

    with cf.ThreadPoolExecutor(8) as ex:
        for k, f in enumerate(cf.as_completed([ex.submit(one, n) for n in names]), 1):
            f.result()
            if k % 200 == 0:
                log(f"  {k}/{len(names)}")


def stage_skindisnet(targets):
    wanted = {t["sub"] for t in targets}  # e.g. Preprocessed/CD/CD_262.jpg - same as the archive path
    folders = {posixpath.dirname(w) for w in wanted}
    remote_zip_extract(MENDELEY_SKINDISNET, os.path.join(STAGE, "SkinDisNet"),
                       lambda n: posixpath.dirname(n) in folders and n.lower().endswith(IMG_EXT), plain_session)


def stage_dermacon(targets, full=False):
    s = plain_session()
    meta = os.path.join(ROOT, "data", "raw", "DermaCon-IN", "METADATA")
    for fid, name in DERMACON_META.items():  # format=original gives the uploaded CSV instead of Dataverse's .tab
        download_file(f"{DATAVERSE}{fid}?format=original", os.path.join(meta, name), s)
    for fid, folder in DERMACON_ZIPS.items():
        need = {posixpath.basename(t["sub"]) for t in targets if t["sub"].startswith(folder + "/")}
        log(f"  {folder}: {len(need)} images needed")
        remote_zip_extract(f"{DATAVERSE}{fid}", os.path.join(STAGE, "DermaCon-IN", folder.split("/")[0]),
                           lambda n: n.lower().endswith(IMG_EXT) and (full or posixpath.basename(n) in need),
                           plain_session)


def kaggle_session():
    path = os.path.join(os.path.expanduser("~"), ".kaggle", "kaggle.json")
    user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    if not (user and key):
        if not os.path.exists(path):
            raise SystemExit(f"No Kaggle token: put kaggle.json at {path} (kaggle.com > Settings > API > Create New Token)")
        with open(path, encoding="utf-8") as f:
            tok = json.load(f)
        user, key = tok["username"], tok["key"]

    def factory():
        s = plain_session()
        s.auth = (user, key)
        return s
    return factory


def stage_kaggle(source, targets):
    factory = kaggle_session()
    folders = {posixpath.dirname(t["sub"]) for t in targets}  # class folders, flattened in the CSVs
    url = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE[source]}"
    dest = os.path.join(STAGE, source)
    try:
        remote_zip_extract(url, dest, lambda n: n.lower().endswith(IMG_EXT)
                           and posixpath.basename(posixpath.dirname(n)) in folders, factory)
    except IOError as e:  # no range support: fall back to the whole archive
        log(f"  range read failed ({e}); downloading the whole archive")
        zpath = os.path.join(dest, "_archive.zip")
        download_file(url, zpath, factory())
        extract_local_zip(zpath, dest, folders)
        os.remove(zpath)


def extract_local_zip(zpath, dest, folders):
    """Extract the images of the wanted class folders from a zip on disk into the staging folder."""
    n_out = 0
    with zipfile.ZipFile(zpath) as zf:
        for n in zf.namelist():
            if (safe_member(n) and n.lower().endswith(IMG_EXT)
                    and posixpath.basename(posixpath.dirname(n)) in folders):
                out = os.path.join(dest, *n.split("/"))
                if not os.path.exists(out):
                    os.makedirs(os.path.dirname(out), exist_ok=True)
                    with zf.open(n) as src, open(out + ".part", "wb") as fo:
                        shutil.copyfileobj(src, fo)
                    os.replace(out + ".part", out)
                n_out += 1
    log(f"  {n_out} images from the wanted folders in {os.path.basename(zpath)}")


def stage_local_zip(source, targets, zpath):
    """For an archive the user downloaded by hand (e.g. from the Kaggle website), instead of the API."""
    folders = {posixpath.dirname(t["sub"]) for t in targets}  # class folders, flattened in the CSVs
    extract_local_zip(zpath, os.path.join(STAGE, source), folders)


# ── Place: match staged files to targets by name, confirm by hash, fall back to hash search ───────────────────────
def staged_files(source):
    out = []
    for dp, _, fs in os.walk(os.path.join(STAGE, source)):
        out += [os.path.join(dp, f) for f in fs if f.lower().endswith(IMG_EXT)]
    return out


def check(t, path):
    """'exact', 'tolerance' or None for a candidate file against the stored hashes of target t."""
    try:
        dh, ph = image_hashes(path)
    except Exception:  # noqa: BLE001 - unreadable file
        return None
    a, b = hamming(dh, t["dhash"]), hamming(ph, t["phash"])
    if a == 0 and b == 0:
        return "exact"
    return "tolerance" if a <= DH_TOL and b <= PH_TOL else None


def place(source, targets):
    files = staged_files(source)
    by_key, by_name = {}, {}
    for p in files:
        parts = p.replace("\\", "/").split("/")
        by_key.setdefault((parts[-2], parts[-1]), []).append(p)
        by_name.setdefault(parts[-1], []).append(p)
    results, unmatched = {}, []
    for t in targets:
        parts = t["sub"].split("/")
        cands = by_key.get((parts[-2], parts[-1])) if len(parts) > 1 else None
        cands = cands or by_name.get(parts[-1], [])
        hit = None
        for c in cands:
            how = check(t, c) if t["hash_ok"] else "unverified"
            if how:
                hit = (c, how)
                break
        if hit:
            results[t["csv_path"]] = hit
        else:
            unmatched.append(t)
    if unmatched and files:
        log(f"  {len(unmatched)} not found by name: hash search over {len(files)} staged files")
        pool = {}
        for p in files:
            try:
                pool[p] = image_hashes(p)
            except Exception:  # noqa: BLE001
                pass
        for t in unmatched:
            if not t["hash_ok"]:
                continue
            best = min(pool.items(), key=lambda kv: hamming(kv[1][0], t["dhash"]) + hamming(kv[1][1], t["phash"]),
                       default=None)
            if best:
                a, b = hamming(best[1][0], t["dhash"]), hamming(best[1][1], t["phash"])
                if a <= DH_TOL and b <= PH_TOL:
                    results[t["csv_path"]] = (best[0], "exact" if a == b == 0 else "tolerance")
    for t in targets:
        hit = results.get(t["csv_path"])
        if hit and not os.path.exists(t["dest"]):
            os.makedirs(os.path.dirname(t["dest"]), exist_ok=True)
            shutil.copy2(hit[0], t["dest"])
    n = len(targets)
    log(f"  placed {len(results)}/{n} (exact {sum(h[1] == 'exact' for h in results.values())}, "
        f"tolerance {sum(h[1] == 'tolerance' for h in results.values())}, "
        f"unverified {sum(h[1] == 'unverified' for h in results.values())})")


# ── Verify ────────────────────────────────────────────────────────────────────────────────────────────────────────
def verify(targets):
    rows, stats = [], {}
    for t in targets:
        if not t["clean"]:
            continue
        if not os.path.exists(t["dest"]):
            status = "missing"
        elif not t["hash_ok"]:
            status = "unverified"
        else:
            status = check(t, t["dest"]) or "mismatch"
        for s in t["clean"]:
            st = stats.setdefault((t["source"], s), {"expected": 0, "exact": 0, "tolerance": 0, "unverified": 0,
                                                     "mismatch": 0, "missing": 0})
            st["expected"] += 1
            st[status] += 1
        if status in ("missing", "mismatch"):
            rows.append({"image_path": t["csv_path"], "source": t["source"], "label": t["label"],
                         "splits": "+".join(t["clean"]), "status": status})
    cols = ["expected", "exact", "tolerance", "unverified", "mismatch", "missing"]
    lines = ["# Restore of data/raw for the clean splits", "",
             f"Generated by `data/restore_raw.py verify` on {time.strftime('%Y-%m-%d %H:%M')}. "
             f"exact = dHash and pHash identical to the label audit; tolerance = within the audit's exact-duplicate "
             f"tier (dHash <= {DH_TOL}, pHash <= {PH_TOL}).", "",
             "| source | split | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    tot = {c: 0 for c in cols}
    for (src, s) in sorted(stats, key=lambda k: (k[0], SPLITS.index(k[1]))):
        st = stats[(src, s)]
        lines.append(f"| {src} | {s} | " + " | ".join(str(st[c]) for c in cols) + " |")
        for c in cols:
            tot[c] += st[c]
    lines.append("| **all** | | " + " | ".join(f"**{tot[c]}**" for c in cols) + " |")
    with open(os.path.join(ROOT, ".bench", "restore_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(ROOT, ".bench", "restore_missing.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "source", "label", "splits", "status"])
        w.writeheader()
        w.writerows(rows)
    log("\n".join(lines))


STAGERS = {"SCIN": stage_scin, "SkinDisNet": stage_skindisnet, "DermaCon-IN": stage_dermacon,
           "SkinDiseaseImage": lambda t: stage_kaggle("SkinDiseaseImage", t),
           "DermNet": lambda t: stage_kaggle("DermNet", t)}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("download", "verify"):
        raise SystemExit(__doc__)
    targets = load_targets()
    if sys.argv[1] == "verify":
        verify(targets)
        return
    which = sys.argv[2] if len(sys.argv) > 2 else "all"
    zpath = sys.argv[sys.argv.index("--zip") + 1] if "--zip" in sys.argv else None
    if zpath and which == "all":
        raise SystemExit("--zip needs one source, e.g.: download DermNet --zip data/raw/DermNet.zip")
    for src in (STAGERS if which == "all" else [which]):
        mine = [t for t in targets if t["source"] == src]
        log(f"[{src}] {len(mine)} images listed in index.csv")
        try:
            stage_local_zip(src, mine, zpath) if zpath else STAGERS[src](mine)
        except SystemExit as e:
            log(f"  skipped: {e}")
            continue
        place(src, mine)


if __name__ == "__main__":
    main()
