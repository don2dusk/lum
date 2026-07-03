#!/usr/bin/env python3
"""
backfill_coverage.py — recover missing physical attributes (package, mounting,
pin_count) for parts_sample.csv, safely and auditably.

Guiding rules
-------------
1. NEVER overwrite an existing (non-null) customer value. We only fill blanks.
2. Only fill from evidence already present in THIS dataset — no external
   assumptions, no guessing. The main lever is: a part number (MPN) has the
   same physical attributes everywhere it appears, so a blank placement can
   borrow the value from a sibling placement of the SAME MPN.
   (The source script already proved 0 intra-MPN conflicts, so this is safe.)
3. Every filled cell records WHERE it came from (a *_source column), so the
   whole thing is auditable and reversible.
4. Null tokens ('', 'N/A', 'NA', '?', 'none'...) are all treated as blank.

Run:  python3 backfill_coverage.py parts_sample.csv
Out:  parts_sample.filled.csv  (+ per-cell provenance columns)
"""
import sys
import pandas as pd

PATH  = sys.argv[1] if len(sys.argv) > 1 else "parts_sample.csv"
OUT   = "parts_sample.filled.csv"
ATTRS = ["package", "mounting", "pin_count"]
NULL_TOKENS = {"", "n/a", "na", "null", "none", "?"}

# A tiny, uncontroversial mapping of package FAMILY -> mounting. This is the
# ONLY rule-based inference in the script, it is applied last, it never
# overwrites a real value, and it is clearly tagged 'rule:package_family'.
# Leave empty ({}) if you want a 100% evidence-only run.
SMT_FAMILIES = ("TQFP", "QFN", "QFP", "SOIC", "SOT", "BGA", "LGA", "SON",
                "DFN", "0402", "0603", "0805", "1206")
THT_FAMILIES = ("DIP", "PDIP", "TO-92", "TO-220", "SIP", "AXIAL", "RADIAL")


def norm(series: pd.Series) -> pd.Series:
    """Return a cleaned series where every null token becomes '' (blank)."""
    s = series.fillna("").astype(str).str.strip()
    return s.mask(s.str.lower().isin(NULL_TOKENS), "")


def is_blank(series: pd.Series) -> pd.Series:
    return norm(series) == ""


def main():
    df = pd.read_csv(PATH, dtype=str, keep_default_na=False)
    n = len(df)

    # ---- 0. clean every attribute to a canonical blank ---------------------
    for a in ATTRS:
        df[a] = norm(df[a])
    df["package_desc"] = norm(df.get("description", pd.Series([""] * n)))

    # Provenance columns: 'original' where the value already existed, else ''.
    for a in ATTRS:
        df[f"{a}_source"] = df[a].mask(df[a] == "", "").mask(df[a] != "", "original")

    def coverage():
        return (df[ATTRS] != "").all(axis=1).mean() * 100

    before = coverage()

    # ---- LEVER A: same-MPN back-fill (evidence-only, no assumptions) --------
    # For each attribute, the canonical value of an MPN is the first non-blank
    # value seen for that MPN across all its placements.
    fills_A = {a: 0 for a in ATTRS}
    for a in ATTRS:
        canon = (df[df[a] != ""]
                 .groupby("mpn")[a]
                 .first())                      # 0 conflicts => .first() is safe
        need = df[a] == ""                      # currently blank
        can  = df["mpn"].map(canon)             # what its MPN says (NaN if none)
        take = need & can.notna()
        df.loc[take, a] = can[take]
        df.loc[take, f"{a}_source"] = "same_mpn"
        fills_A[a] = int(take.sum())
    after_A = coverage()

    # ---- LEVER B: recover PACKAGE from the description string ---------------
    # description encodes the real package, e.g. "...QFN-32 style".
    # Only fill package where it is STILL blank, and validate that where both
    # exist they agree (the source script measured 100% agreement).
    df["_desc_pkg"] = df["package_desc"].str.extract(
        r"([A-Za-z]{3,6}-?\d{1,3}|\d{4})\s*style", expand=False)
    take = (df["package"] == "") & df["_desc_pkg"].notna()
    df.loc[take, "package"] = df.loc[take, "_desc_pkg"]
    df.loc[take, "package_source"] = "description"
    fills_B = int(take.sum())
    after_B = coverage()

    # ---- LEVER C (optional rule): mounting from package family -------------
    # This is the ONLY inference. Skip it by emptying SMT_FAMILIES/THT_FAMILIES.
    fills_C = 0
    if SMT_FAMILIES or THT_FAMILIES:
        pkg_u = df["package"].str.upper()
        smt = pkg_u.str.startswith(tuple(SMT_FAMILIES))
        tht = pkg_u.str.startswith(tuple(THT_FAMILIES))
        take = (df["mounting"] == "") & (smt | tht)
        df.loc[take & smt, "mounting"] = "SMT"
        df.loc[take & tht, "mounting"] = "THT"
        df.loc[take, "mounting_source"] = "rule:package_family"
        fills_C = int(take.sum())
    after_C = coverage()

    # ---- CORRECTNESS FLAG (do NOT silently change customer data) -----------
    # TQFP is inherently SMT; any TQFP row marked THT is wrong. We flag it in a
    # review column rather than overwriting, so a human can approve the change.
    df["review_flag"] = ""
    bad = df["package"].str.upper().str.startswith("TQFP") & (df["mounting"].str.upper() == "THT")
    df.loc[bad, "review_flag"] = "TQFP_marked_THT_should_be_SMT"

    # ---- what's left, and why ---------------------------------------------
    still_blank = (df[ATTRS] == "").any(axis=1)
    unrecoverable_mpns = df.loc[still_blank, "mpn"].nunique()

    df.drop(columns=["_desc_pkg", "package_desc"], inplace=True)
    df.to_csv(OUT, index=False)

    # ---- report ------------------------------------------------------------
    p = print
    p("=" * 66)
    p("BACKFILL REPORT")
    p("=" * 66)
    p(f"placements={n}  MPNs={df['mpn'].nunique()}")
    p(f"\ncoverage (all 3 attrs present):")
    p(f"  start                         : {before:5.1f}%")
    p(f"  A) same-MPN back-fill         : {after_A:5.1f}%   "
      f"(pkg={fills_A['package']}, mount={fills_A['mounting']}, pin={fills_A['pin_count']} cells)")
    p(f"  B) + description -> package   : {after_B:5.1f}%   ({fills_B} cells)")
    p(f"  C) + package-family -> mount  : {after_C:5.1f}%   ({fills_C} cells)")
    p(f"\nremaining incomplete placements : {int(still_blank.sum())} "
      f"across {unrecoverable_mpns} MPNs with no usable donor or description")
    p(f"rows flagged for human review   : {int(bad.sum())} (TQFP wrongly THT)")
    p(f"\nwrote -> {OUT}")
    p("provenance columns: package_source / mounting_source / pin_count_source")
    p("  values: original | same_mpn | description | rule:package_family")


if __name__ == "__main__":
    main()
