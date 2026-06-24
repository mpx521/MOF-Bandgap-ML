"""
Zeo++ batch — compute void fraction and surface area for all QMOF structures
============================================================================
For every QMOF structure: export to CIF (pymatgen) → run Zeo++ network with the
high-accuracy (-ha) flag → parse void fraction (POAV) and accessible surface
area (ASA). Runs in parallel across CPU cores.

Probe parameters (same as the QMOF / standard porosimetry convention):
  void fraction : -ha -volpo  1.86 1.86 2000   (He-sized probe, 1.86 Å)
  surface area  : -ha -sa     1.86 1.86 2000   (N2-sized probe, 1.86 Å)
  chan_radius = probe_radius = 1.86 Å, 2000 Monte-Carlo samples per atom.

Reads  : qmof_database/qmof_structure_data.json
Writes : out/zeopp_results.csv   (qmof_id, void_fraction, asa_m2_g, asa_m2_cm3,
                                   av_cm3_g, density_zeo, status)
Resumable: rows already present in zeopp_results.csv are skipped.
"""

import os, json, csv, subprocess, tempfile, shutil
from concurrent.futures import ProcessPoolExecutor, as_completed

BASE     = os.path.dirname(os.path.abspath(__file__))
STRUCT   = os.path.join(BASE, "qmof_database", "qmof_structure_data.json")
OUT      = os.path.join(BASE, "out"); os.makedirs(OUT, exist_ok=True)
RESULTS  = os.path.join(OUT, "zeopp_results.csv")
NETWORK  = "/Applications/anaconda3/envs/zeopp/bin/network"

PROBE      = 1.86      # Å, He/N2-sized probe
CHAN       = 1.86      # Å, channel radius
NSAMPLES   = 2000      # MC samples per atom
N_WORKERS  = max(1, (os.cpu_count() or 4) - 1)
TIMEOUT    = 120       # s per Zeo++ call (skip pathological cells)

FIELDS = ["qmof_id","void_fraction","av_cm3_g","asa_m2_g","asa_m2_cm3",
          "density_zeo","status"]

def _read(path):
    try:
        with open(path) as f: return f.read()
    except Exception: return ""

def parse_volpo(text):
    for line in text.splitlines():
        if line.startswith("@"):
            toks = line.split()
            d = {}
            for i, t in enumerate(toks):
                if t.endswith(":") and i+1 < len(toks):
                    d[t[:-1]] = toks[i+1]
            return (float(d.get("POAV_Volume_fraction", "nan")),
                    float(d.get("POAV_cm^3/g", "nan")),
                    float(d.get("Density", "nan")))
    return (float("nan"),)*3

def parse_sa(text):
    for line in text.splitlines():
        if line.startswith("@"):
            toks = line.split()
            d = {}
            for i, t in enumerate(toks):
                if t.endswith(":") and i+1 < len(toks):
                    d[t[:-1]] = toks[i+1]
            return (float(d.get("ASA_m^2/g", "nan")),
                    float(d.get("ASA_m^2/cm^3", "nan")))
    return (float("nan"),)*2

def run_one(args):
    qid, struct_dict = args
    from pymatgen.core import Structure
    import warnings; warnings.filterwarnings("ignore")
    tmp = tempfile.mkdtemp(prefix="zeo_")
    try:
        cif = os.path.join(tmp, "s.cif")
        Structure.from_dict(struct_dict).to(filename=cif, fmt="cif")
        vf = av = sa_g = sa_v = dens = float("nan"); status = "ok"
        volpo_out = os.path.join(tmp,"o.volpo")
        sa_out    = os.path.join(tmp,"o.sa")
        try:
            subprocess.run([NETWORK,"-ha","-volpo",str(CHAN),str(PROBE),
                            str(NSAMPLES),volpo_out,cif],
                           capture_output=True,text=True,timeout=TIMEOUT)
            vf, av, dens = parse_volpo(_read(volpo_out))
        except subprocess.TimeoutExpired:
            status = "volpo_timeout"
        try:
            subprocess.run([NETWORK,"-ha","-sa",str(CHAN),str(PROBE),
                            str(NSAMPLES),sa_out,cif],
                           capture_output=True,text=True,timeout=TIMEOUT)
            sa_g, sa_v = parse_sa(_read(sa_out))
        except subprocess.TimeoutExpired:
            status = "sa_timeout" if status=="ok" else status
        return dict(qmof_id=qid, void_fraction=vf, av_cm3_g=av,
                    asa_m2_g=sa_g, asa_m2_cm3=sa_v, density_zeo=dens, status=status)
    except Exception as e:
        return dict(qmof_id=qid, void_fraction=float("nan"), av_cm3_g=float("nan"),
                    asa_m2_g=float("nan"), asa_m2_cm3=float("nan"),
                    density_zeo=float("nan"), status=f"err:{type(e).__name__}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def main():
    if not os.path.exists(NETWORK):
        raise SystemExit(f"Zeo++ binary not found: {NETWORK}")
    print("Loading structures …")
    with open(STRUCT) as f:
        recs = json.load(f)
    print(f"  {len(recs)} structures")

    done = set()
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            done = {r["qmof_id"] for r in csv.DictReader(f)}
        print(f"  resuming: {len(done)} already computed")

    todo = [(r["qmof_id"], r["structure"]) for r in recs if r["qmof_id"] not in done]
    print(f"  to compute: {len(todo)}  on {N_WORKERS} workers")

    new = not os.path.exists(RESULTS)
    fh = open(RESULTS, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if new: w.writeheader(); fh.flush()

    n = 0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(run_one, t): t[0] for t in todo}
        for fut in as_completed(futs):
            w.writerow(fut.result()); n += 1
            if n % 200 == 0:
                fh.flush(); print(f"  {n}/{len(todo)} done", flush=True)
    fh.close()
    print(f"Done. wrote {n} rows → {RESULTS}")

if __name__ == "__main__":
    main()
