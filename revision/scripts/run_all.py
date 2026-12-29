"""Stream all ROAMM synced runs from OpenNeuro: download -> extract -> delete. Resumable."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the revision/ folder
import os, re, subprocess, sys, urllib.request, json
from concurrent.futures import ThreadPoolExecutor

BUCKET = "https://s3.amazonaws.com/openneuro.org"
CACHE = f"{ROOT}/cache"
DL = f"{ROOT}/data_dl"
os.makedirs(CACHE, exist_ok=True); os.makedirs(DL, exist_ok=True)


def list_keys():
    keys, tok = [], None
    while True:
        u = f"{BUCKET}?list-type=2&prefix=ds007629/derivatives/synced/"
        if tok:
            u += "&continuation-token=" + urllib.parse.quote(tok)
        x = urllib.request.urlopen(u, timeout=60).read().decode()
        keys += re.findall(r"<Key>(.*?\.pkl)</Key>", x)
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", x)
        if not m:
            return keys
        tok = m.group(1)


def job(key):
    m = re.search(r"sub-(\d+)_task-ReMind_run-(\d+)_mldata", key)
    subj, run = "s" + m.group(1), m.group(2)
    if os.path.exists(f"{CACHE}/{subj}_run{run}_meta.json"):
        return f"skip {subj} {run}"
    pkl = f"{DL}/{subj}_{run}.pkl"
    for attempt in range(3):
        r = subprocess.run(["curl", "-s", "--fail", "--max-time", "600", "-o", pkl, f"{BUCKET}/{key}"])
        if r.returncode == 0:
            break
    else:
        return f"DOWNLOAD FAIL {key}"
    # safety: extract_run.py loads via safeload.SafeUnpickler (allowlisted pandas/numpy classes only)
    r = subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "extract_run.py"), pkl, CACHE, subj, run, "--ica"],
                       capture_output=True, text=True)
    os.remove(pkl)
    if r.returncode != 0:
        return f"EXTRACT FAIL {subj} {run}: {r.stderr[-800:]}"
    return r.stdout.strip().splitlines()[-1] if r.stdout.strip() else f"done {subj} {run}"


if __name__ == "__main__":
    import urllib.parse
    keys = list_keys()
    print(len(keys), "runs", flush=True)
    with ThreadPoolExecutor(2) as ex:
        for res in ex.map(job, keys):
            print(res, flush=True)
    print("ALL DONE", flush=True)
