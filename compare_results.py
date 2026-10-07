#!/usr/bin/env python3
"""Bandingkan dua berkas paper_numbers.json (mis. hasil run Anda vs hasil di artikel) untuk uji reproduksi.

Contoh:  python compare_results.py output/tables/paper_numbers.json hasil_acuan/paper_numbers.json --tol 1e-4
Kunci 'env' (versi pustaka dan platform) diabaikan karena bergantung pada lingkungan.
"""
import argparse, json, math, sys

IGNORE = {"env"}

def walk(a, b, path, tol, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if not path and k in IGNORE: continue
            if k not in a or k not in b: out.append((path + [k], "hanya ada di salah satu berkas", None)); continue
            walk(a[k], b[k], path + [k], tol, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): out.append((path, f"panjang berbeda {len(a)} vs {len(b)}", None)); return
        for i, (x, y) in enumerate(zip(a, b)): walk(x, y, path + [str(i)], tol, out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if not math.isclose(a, b, rel_tol=0, abs_tol=tol): out.append((path, a, b))
    elif a != b:
        out.append((path, a, b))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--tol", type=float, default=1e-4)
    x = ap.parse_args(); out = []
    walk(json.load(open(x.a)), json.load(open(x.b)), [], x.tol, out)
    for p, u, v in out: print("/".join(p), "|", u, "vs", v)
    print(f"\n{len(out)} perbedaan (toleransi {x.tol})")
    sys.exit(1 if out else 0)
