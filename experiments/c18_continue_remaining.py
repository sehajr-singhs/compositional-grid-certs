"""Continuation of c18 for the two slices the first full run didn't finish
(the background process died silently partway through slice (4,7), no error
logged). Reuses slice (5,6)'s already-obtained, verified result and only
computes (4,7) and (1,9), then writes the same combined JSON the original
run() would have produced.
"""
import os, sys, time, json
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "src")))
sys.path.insert(0, _HERE)

from system_bridge import load_bridge                        # noqa: E402
from energy_cert import energy_consts                          # noqa: E402
from structured_cert import structured_certificate              # noqa: E402
from c8_neural_residual import build_data, pick_train_pairs, EVAL_PAIRS, ACTIVE  # noqa: E402
from c18_sos_certificate import run_one_slice, RES              # noqa: E402

# already computed and verified in the prior (partially-completed) run's log
SLICE_5_6_RESULT = dict(pair=[5, 6], degree=5, bab_radius_rad=1.6340, bab_radius_deg=93.6,
                        bab_coverage_pct=27.8, sos_radius_rad=1.6373, sos_radius_deg=93.8,
                        sos_coverage_pct=28.0, winner="TIE")

REMAINING = [(4, 7), (1, 9)]


def run():
    t0 = time.time()
    s = load_bridge(); ec = energy_consts(s)
    eps = structured_certificate(s, ACTIVE)["cert"]["eps"]
    train_pairs = pick_train_pairs(s)
    ev_x, ev_st, tr_x, tr_st = build_data(s, ec, train_pairs)

    print(f"=== c18 CONTINUE: remaining slices {REMAINING} (slice (5,6) reused from prior run) ===",
          flush=True)

    rows = [SLICE_5_6_RESULT]
    for pair in REMAINING:
        print(f"\n[heartbeat] starting slice {pair} at {time.strftime('%H:%M:%S')} ...", flush=True)
        t = time.time()
        r = run_one_slice(s, ec, eps, pair, ev_x, ev_st)
        print(f"[heartbeat] slice {pair} finished in {time.time()-t:.0f}s", flush=True)
        if r is not None:
            rows.append(r)
        else:
            print(f"  WARNING: slice {pair} failed sanity check or errored, skipped.")

    if len(rows) == len(EVAL_PAIRS):
        mean_bab = round(float(np.mean([r["bab_coverage_pct"] for r in rows])), 1)
        mean_sos = round(float(np.mean([r["sos_coverage_pct"] for r in rows])), 1)
        print(f"\n{'='*70}\n=== FULL RESULT, all {len(EVAL_PAIRS)} slices ===")
        for r in rows:
            print(f"  {r['pair']}: BaB {r['bab_radius_deg']}deg/{r['bab_coverage_pct']}%  "
                  f"SOS {r['sos_radius_deg']}deg/{r['sos_coverage_pct']}%  ({r['winner']})")
        print(f"  MEAN COVERAGE: BaB {mean_bab}%  SOS {mean_sos}%")
        out = dict(title="c18 full: SOS vs interval BaB on all 3 eval slices",
                  eps=round(eps, 5), slices=rows,
                  mean_bab_coverage_pct=mean_bab, mean_sos_coverage_pct=mean_sos,
                  seconds=round(time.time() - t0, 1))
        with open(os.path.join(RES, "c18_sos_certificate_full.json"), "w") as f:
            json.dump(out, f, indent=2)
        print(f"\n{out['seconds']}s total, wrote c18_sos_certificate_full.json")
    else:
        print(f"\nINCOMPLETE: only {len(rows)}/{len(EVAL_PAIRS)} slices succeeded, not writing JSON.")


if __name__ == "__main__":
    run()
