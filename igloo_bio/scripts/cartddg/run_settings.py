"""Fingerprint the settings a stored cartesian_ddg result depends on.

Example:
    import run_settings
    settings, fp = run_settings.current()
"""
import functools
import hashlib
import json
import os

STAMP = "settings.txt"              # in each result directory: the fingerprint
ATTEMPT_SETTINGS = "settings.json"  # in each attempt directory: settings + fingerprint


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _flag_lines(path):
    with open(path) as fh:
        return [ln.strip() for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]


def fingerprint(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]


@functools.lru_cache(maxsize=None)
def current():
    """Return (settings, fingerprint) for what env.sh configures now."""
    env = os.environ
    s = {
        "relaxed_pdb_sha256": _sha256(env["RELAXED_PDB"]),
        "ddg_flags": _flag_lines(env["DDG_FLAGS"]),
        "score_weights": env["SCORE_WEIGHTS"],
        "fa_max_dis": env["FA_MAX_DIS"],
        "bbnbrs": env["DDG_BBNBRS"],
        "optimize_proline": env["DDG_OPTIMIZE_PROLINE"],
        "rosetta": f"{env['ROSETTA_MODULES']} {env['BIN_DDG']}",
    }
    if s["optimize_proline"] == "true":
        s["frag_nbrs"] = env["DDG_FRAG_NBRS"]
    return s, fingerprint(s)


def _write_atomic(path, text):
    tmp = os.path.join(os.path.dirname(path), f".{os.path.basename(path)}.tmp")
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, path)


def write_attempt(attempt):
    settings, fp = current()
    _write_atomic(os.path.join(attempt, ATTEMPT_SETTINGS),
                  json.dumps({"fingerprint": fp, "settings": settings}, indent=1) + "\n")


def read_attempt(attempt):
    """Return the fingerprint an attempt ran under, or None if it has none."""
    try:
        with open(os.path.join(attempt, ATTEMPT_SETTINGS)) as fh:
            return json.load(fh).get("fingerprint")
    except (FileNotFoundError, ValueError):
        return None


def write_stamp(result_dir, fp, note=None):
    _write_atomic(os.path.join(result_dir, STAMP), fp + "\n" + (f"# {note}\n" if note else ""))


def read_stamp(result_dir):
    """Return the fingerprint a result was made under, or None if it has none."""
    try:
        with open(os.path.join(result_dir, STAMP)) as fh:
            return fh.readline().strip() or None
    except FileNotFoundError:
        return None
