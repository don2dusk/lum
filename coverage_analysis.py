#!/usr/bin/env python3
"""
parts_sample.csv — manufacturing-data-quality / coverage analysis.

Coverage = share of placements (or parts) that have ALL THREE physical
attributes present: package, mounting, pin_count. These are required to cost a part.

Run:  python3 coverage_analysis.py parts_sample.csv
"""
import sys, re
import pandas as pd

PATH = sys.argv[1] if len(sys.argv) > 1 else "parts_sample.csv"
ATTRS = ["package", "mounting", "pin_count"]

# Missing values appear as empty strings AND literal null-tokens. Treat all as null.
NULL_TOKENS = {"", "n/a", "na", "null", "none", "?"}
def is_null(series):
    return series.fillna("").str.strip().str.lower().isin(NULL_TOKENS)

df = pd.read_csv(PATH, dtype=str, keep_default_na=False)
present = pd.DataFrame({a: ~is_null(df[a]) for a in ATTRS})

def coverage(mask_df):
    return mask_df.all(axis=1).mean() * 100

# ---------------------------------------------------------------- 1. THE PROBLEM
print("="*70, "\n1. SIZE OF THE PROBLEM\n", "="*70)
print(f"placements={len(df)}  distinct MPNs={df['mpn'].nunique()}  tenants={df['tenant_id'].nunique()}")

# The parsing trap: naive empty-only test vs correct null-token test
naive = (df[ATTRS] != "").all(axis=1).mean() * 100
correct = coverage(present)
print(f"\nNaive coverage  (empty-string only) : {naive:.1f}%   <-- WRONG, overstates")
print(f"Correct coverage (all null tokens)  : {correct:.1f}%")
print(f"tenant_04 (uses 'N/A' literals): naive="
      f"{(df[df.tenant_id=='tenant_04'][ATTRS]!='').all(axis=1).mean()*100:.1f}%  "
      f"correct={coverage(present[df.tenant_id=='tenant_04']):.1f}%")

# ---------------------------------------------------------------- 2. THE CAUSE
print("\n", "="*70, "\n2. WHY IT'S MISSING\n", "="*70, sep="")
n_present = present.sum(axis=1)
print("attrs-present per row (0/1/2/3): missingness is whole-row, not per-field:")
print(n_present.value_counts().sort_index().to_string())

# Are attributes internally consistent within an MPN? (pre-condition for safe backfill)
conflicts = {a: (df[~is_null(df[a])].groupby("mpn")[a].nunique() > 1).sum() for a in ATTRS}
print(f"\nintra-MPN value conflicts (must be 0 to backfill safely): {conflicts}")

# ---------------------------------------------------------------- 3. THE FIX (recovery chain)
print("\n", "="*70, "\n3. RECOVERY CHAIN\n", "="*70, sep="")
filled = present.copy()

# Lever A: back-fill each missing attr from another placement of the SAME MPN
for a in ATTRS:
    canon = df[~is_null(df[a])].groupby("mpn")[a].first()
    filled[a] = present[a] | (is_null(df[a]) & df["mpn"].isin(canon.index))
print(f"A) same-MPN back-fill      : {correct:.1f}% -> {coverage(filled):.1f}%")

# Lever B: recover PACKAGE from description ("...QFN-32 style"); validate agreement first
df["desc_pkg"] = df["description"].str.extract(r"([A-Za-z]{3,6}-?\d{1,3}|\d{4})\s*style", expand=False)
both = df[~is_null(df["package"]) & df["desc_pkg"].notna()]
agree = (both["package"].str.upper() == both["desc_pkg"].str.upper()).mean() * 100
print(f"   (description vs structured package agreement where both present: {agree:.0f}%)")
filled["package"] = filled["package"] | df["desc_pkg"].notna()
print(f"B) + description->package  : -> {coverage(filled):.1f}%  (ceiling from these two levers)")

# Correctness (not coverage): TQFP is inherently SMT, so TQFP-##/THT is wrong
tqfp_tht = (df["package"].str.upper().str.startswith("TQFP") &
            (df["mounting"].str.upper() == "THT")).sum()
print(f"\nCORRECTNESS BUG: TQFP packages wrongly flagged THT (should be SMT): {tqfp_tht} rows")

junk = {"Shenzhen Trading Co", "Acme Components", "?", "OEM Parts", "Generic"}
print(f"placeholder/junk manufacturer rows (sourcing risk, not a coverage blocker): "
      f"{df['manufacturer_name'].isin(junk).sum()}")
