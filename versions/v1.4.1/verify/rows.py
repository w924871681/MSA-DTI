"""Rebuild all 80 data rows of Tables 5, S4, S5, S6 and S11.
Recompute risks from task MSE. Use archived filtered aggregates for PAVE and LEAD.
"""

import json, re
from pathlib import Path

r = Path(__file__).resolve().parents[1]
m = r / "manuscript"
b = r / "build"
rd = lambda p: p.read_text(encoding="utf-8")
observations = []
import pandas as pd, numpy as np

q = b / "publication_data"
z = pd.read_csv(q / "deployment_events_720.csv.gz")
u = pd.read_csv(q / "external_deployments.csv.gz")
base_sc = pd.read_csv(q / "primary_task_scores.csv")
az = z.query("stage=='azure'")
e = z.query("stage=='E'")


def table(n):
    return [
        (
            s.split(" & ")[0],
            re.sub(r"\\textbf\{([^}]+)\}", r"\1", s.strip().removesuffix(r"\\"))
            .strip()
            .split(" & ")[1:],
        )
        for s in rd(m / "tables" / (n + ".tex")).splitlines()
        if " & " in s
    ][1:]


def check(label, seen, calc):
    expected = []
    for a, v in zip(seen, calc, strict=True):
        if isinstance(v, str):
            expected.append(v)
        elif pd.isna(v):
            expected.append("N/F")
        else:
            vv = a.replace(r"\%", "").strip()
            n = len(vv.split(".")[-1]) if "." in vv else 0
            expected.append(format(v, f".{n}f") + (r"\%" if a.endswith(r"\%") else ""))
    observations.append(dict(row=label, recalculated=expected, printed=seen))
    if seen != expected:
        raise ValueError((label, seen, expected))
    return True


def metrics(x, method="", sc=1000):
    suff = "_" + method if method else ""
    f = x["MSE" + suff]
    return (
        np.array(
            [
                f.mean(),
                x["MAE" + suff].mean(),
                x["Worst10" + suff].mean(),
                f.nlargest(int(np.ceil(0.10 * len(f)))).mean(),
            ]
        )
        * sc
    )


def risk(x, method):
    d = x.groupby(["stage", "H", "K", "budget"]).normalization_NTKQ_MSE.transform("mean")
    return (x["MSE_" + method] / d).mean()


for x, n, keys, adapt in [
    (
        z,
        "7x6_coupling",
        ["RA", "ZeroStep", "MSA", "FullVal", "NTK", "Pair", "RGMS"],
        ["StandardFT", "EarlyAdapt", "OutputCalib", "ExternalBypass", "SPA"],
    ),
    (
        u,
        "ufcg_selectors",
        ["NTKQ", "ZeroStep", "MSA", "FullVal", "NTKP", "PairKNN", "RGMS"],
        ["StandardFT", "OutputCalib", "SPA"],
    ),
]:
    ok = 0
    for sel, (_, vs) in zip(keys, table("art_table_supp_" + n), strict=True):
        vals = [risk(x, sel + "__" + k) for k in adapt]
        ok += check(n + sel, vs, vals + [100 * (vals[-1] / vals[0] - 1)])
    print(n, ok)
ok = 0
for k, (_, vs) in zip(
    [
        "pt",
        "RA",
        "ZeroStep",
        "MSA",
        "FullVal",
        "RGMS",
        "NTKQ",
        "ZeroStep",
        "MSA",
        "FullVal",
        "cpu",
        "RGMS",
    ],
    table("table6_external"),
    strict=True,
):
    x = az if ok < 6 else u
    if k == "pt":
        calc = [
            "--",
            *metrics(base_sc.query("stage=='azure' and method=='PT-FT' and budget=='medium'")),
        ]
    else:
        method = (
            "standalone_cpu" if k == "cpu" else k + ("__SPA" if k == "RGMS" else "__StandardFT")
        )
        calc = [
            risk(x, method),
            *metrics(
                x.query("budget=='medium'"), method, 1000 if x is az else np.array([100, 100, 1, 1])
            ),
        ]
    check(("Azure" if x is az else "UFCG", k), vs, calc)
    ok += 1
print("Table5", ok)
shared = pd.read_csv(q / "same_bank_control.csv")
methods = [
    "PT-FT",
    "T-NAS-style",
    "H-Meta-NAS-style（修正）",
    "Reuse-Aware-style",
    "PAVE-style",
    "LEAD-style（完整NTK）",
    "零步验证选型",
    "全部适配后验证",
]
for stage, cohort, pref in [("E", "bitbrains", "bitbrains"), ("azure", "azure", "azure")]:
    ok = 0
    for i, (name, vs) in enumerate(table("art_table_supp_3budgets_" + cohort)):
        bi, j = divmod(i, 9)
        budget = ["tight", "medium", "loose"][bi]
        x = z[(z.stage == stage) & (z.budget == budget)]
        if j == 8:
            count = 120
            vals = metrics(x, "RGMS__SPA")
        else:
            method = methods[j]
            y = base_sc[
                (base_sc.method == method) & (base_sc.stage == stage) & (base_sc.budget == budget)
            ]
            count = int(y.feasible.sum())
            assert len(y) == 120
            if j in (4, 5):
                g = shared[
                    (shared.method == method) & (shared.budget == ["紧", "中", "宽"][bi])
                ].iloc[0]
                vals = [g[pref + "_" + k + "_x1000"] for k in ["mse", "mae", "worst10", "cvar10"]]
            elif j in (3, 6, 7):
                vals = metrics(x, {3: "RA", 6: "ZeroStep", 7: "FullVal"}[j] + "__StandardFT")
            else:
                vals = metrics(y) if count == 120 else ["N/F"] * 4
        ok += check((stage, name, budget), vs, [f"{count}/120", *vals])
    print(cohort, ok)

assert len(observations) == 80
audit = b / "audit"
audit.mkdir(parents=True, exist_ok=True)
(audit / "80_rows.json").write_text(json.dumps(observations, indent=2), encoding="utf8")
# Check the source bank counts and resources independently of the typeset table.
base = r / "foundation/results/current"
bank = json.loads(rd(base / "screening/B_bank.json"))
prof = json.loads(rd(r / "records/budget_resource_profiles.json"))
rows = [s for s in rd(m / "tables/sup_bank.tex").splitlines() if re.match("^A[0-9]+ ", s)]
assert len(bank["decisions"]) == 80
for aid, item in bank["counts"].items():
    assert item["check_wins"] == sum(o["check_point"] == int(aid) for o in bank["decisions"])
    assert item["validation_wins"] == sum(
        o["validation_point"] == int(aid) for o in bank["decisions"]
    )
assert len(rows) == 19 and len(bank["counts"]) == 66
for s in rows:
    fields = s.split(" & ")
    key = fields[0][1:]
    counts = bank["counts"][key]
    assert [int(x) for x in fields[2:4]] == [counts["check_wins"], counts["validation_wins"]]
    arch = [prof[h][key] for h in ("1", "4")]
    assert fields[-2] == " / ".join(f"{i['parameters']:,}" for i in arch)
    assert fields[-1].split("\\")[0] == " / ".join(f"{i['operations'] / 1e6:.3f}" for i in arch)
assert {
    i
    for i, g in bank["counts"].items()
    if int(i) == bank["reference"] or max(g["check_wins"], g["validation_wins"]) >= 2
} == set(prof["1"])
caps = table("art_table_supp_single_cap")
for i, (_, cells) in enumerate(caps):
    j, mode = divmod(i, 3)
    size = sum(
        (mode == 1 or p["parameters"] <= [30000, 100000, 500000][j])
        and (mode == 2 or p["operations"] <= [1500000, 5000000, 20000000][j])
        for p in prof["1"].values()
    )
    assert size == int(cells[1])


def fidelity(file):
    return [s for s in rd(file).splitlines() if s.startswith(("MLP &", "TCN &", "GRU &"))]


fname = "art_table_supp_routing_fidelity.tex"
assert len(fidelity(m / "tables" / fname)) == 3 and fidelity(m / "tables" / fname) == fidelity(
    base / "tables" / fname
)
print("Verified S2, S9 candidate counts and the historical S10(a) row transcription.")
for name in ["deployment_events_720.csv.gz", "external_deployments.csv.gz"]:
    published = pd.read_csv(q / name)
    old = pd.read_csv(r / "records" / name)
    assert published[["slug", "budget"]].equals(old[["slug", "budget"]])
    assert (published.query("H==4").arch_RGMS == published.query("H==4").arch_FullVal).all()
    change = published[["slug", "budget", "stage", "H", "arch_RGMS", "MSE_RGMS__SPA"]].copy()
    change["prior_arch"] = old.arch_RGMS
    change["prior_MSE"] = old.MSE_RGMS__SPA
    change["source"] = np.where(
        change.H == 1, "frozen one-step", "verified four-step paired endpoint"
    )
    change.to_csv(audit / (name.split(".")[0] + "_lineage.csv"), index=False)
    print(name, "changed choices from input:", sum(change.arch_RGMS != change.prior_arch))
