"""Re-aggregate the published supplementary diagnostics from the frozen per-task records."""
from pathlib import Path
import argparse
import hashlib
import gzip
import json
import math

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REPO = ROOT.parent


def read(name, **kwargs):
    return pd.read_csv(DATA / name, float_precision="round_trip", **kwargs)


def near(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12), (a, b)


def verify_source_receipts(cfg):
    for name, rec in cfg["sources"].items():
        path = DATA / name
        if rec["transformation"] == "publication cohort and columns only":
            continue
        content = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
        assert hashlib.sha256(content).hexdigest() == rec["source_sha256"], name


def verify_a(cfg):
    raw = read("A_TASK_RESULTS.csv.gz", dtype={"V_requested": str})
    saved = read("A_SUMMARY.csv", dtype={"V_requested": str})
    assert len(raw) == 6120 and len(saved) == 98 and raw.slug.nunique() == 120
    assert set(raw.stage) == {"E"} and set(raw.budget) == {"medium"} and raw.VM.nunique() == 30
    assert (raw.validation_labels_end <= raw.t_dec).all()
    assert (raw.support_labels_end <= raw.t_dec).all()
    assert (raw.t_dec == raw.future_origin_start).all()
    assert (raw.MSE >= 0).all()
    assert all(math.isclose(a / b, c, rel_tol=1e-10, abs_tol=1e-12)
               for a, b, c in zip(raw.MSE, raw.normscale, raw.norm_risk))
    assert set(raw.loc[raw.task_id == "A1", "V_requested"]) == {
        str(v) for v in cfg["task_A"]["A1_validation_size_sensitivity"]["V_grid"]
    }
    chrono = raw[raw.scope == "full_prefix_chronological_80_20"]
    assert (chrono.support_labels_end <= chrono.validation_origin_start).all()
    recent = raw[raw.task_id == "A4"]
    assert (recent.validation_labels_end < recent.support_origin_start - 95).all()

    def arm(method, v=None):
        frame = raw[raw.method == method]
        if v is not None:
            frame = frame[frame.V_requested == v]
        assert len(frame) == 120
        return frame.set_index("slug", verify_integrity=True).sort_index()

    for row in saved.itertuples():
        vals = arm(row.method, row.V_requested if row.task_id == "A1" else None)
        if row.task_id == "A1":
            ref = arm("MSA-DTI+Full_SPA", row.V_requested) if row.comparison.endswith("at same V") else arm(row.method, "full")
        else:
            ref = arm(row.comparison)
        delta = ref.MSE - vals.MSE
        delta_risk = ref.norm_risk - vals.norm_risk
        near(vals.MSE.mean(), row.MSE)
        near(vals.norm_risk.mean(), row.norm_risk)
        near(vals.MSE.nlargest(12).mean(), row.CVaR10)
        near(delta.mean(), row.paired_MSE_gain)
        near(delta_risk.mean(), row.paired_norm_risk_gain)
        near(100 * (1 - vals.MSE.mean() / ref.MSE.mean()), row.pct_MSE_gain)
        near(100 * (1 - vals.norm_risk.mean() / ref.norm_risk.mean()), row.pct_risk_gain)
        assert (int((delta>1e-12).sum()),int((delta<-1e-12).sum())) == (row.task_wins,row.task_losses)
    arm_msa = "MSA-DTI+Full_SPA"
    windows = {v: float(arm(arm_msa,v).MSE.mean()) for v in ("50","100","300","full")}
    ref = arm("Frozen R44 + SPA, original windows")
    sgd = arm("R44 + full-prefix SGD50")
    high = arm("R44 + full-prefix Adam 20 epochs with early stopping")
    assert sgd.MSE.mean() > ref.MSE.mean()
    wins = int((ref.MSE - high.MSE > 1e-12).sum())
    high_gain = float(100*(1-high.MSE.mean()/ref.MSE.mean()))
    assert [f"{windows[v]:.5f}" for v in windows] == ["0.10847","0.06537","0.01316","0.00387"]
    assert f"{high_gain:.2f}" == "7.23" and wins == 33
    return {"paired_summaries":98,"mse_by_validation_window":windows,
            "full_prefix_sgd50_mse":float(sgd.MSE.mean()),"adam_mse_reduction_pct":high_gain,"adam_wins":wins}


def verify_b():
    b = read("B_TASK_RESULTS.csv")
    summary = read("B_SUMMARY.csv")
    pairs = read("B_PAIRED_COMPARISONS.csv")
    assert len(b) == b.slug.nunique() == 120 and b.VM.nunique() == 30
    methods = (("Standard FT","StdFT"),("EarlyStop-5","Early5"),("Full SPA","SPA"))
    checks = {}
    for lr in ("01","02"):
        for label, prefix in methods:
            expected = summary[summary.cell.str.contains(f"(lr=0.{lr})",regex=False) &
                               summary.cell.str.startswith(label)]
            assert len(expected)==1,(label,lr)
            cell=expected.iloc[0]
            mse=b[f"{prefix}_lr{lr}_MSE"]
            near(mse.mean(),cell.MSE)
            near((mse/b.normscale).mean(),cell.norm_risk)
            near(mse.nlargest(12).mean(),cell.CVaR10)
        s, f = b[f"SPA_lr{lr}_MSE"], b[f"StdFT_lr{lr}_MSE"]
        record = pairs[pairs.comparison.str.startswith(f"Matched lr=0.{lr}:")].iloc[0]
        gain = float(100*(1-s.mean()/f.mean()))
        near(gain,record.mse_reduction_pct)
        assert int((f-s>1e-12).sum()) == int(record.task_wins) == 114
        checks[f"0.{lr}"] = gain
    assert [f"{v:.2f}" for v in checks.values()] == ["12.97","13.28"]
    return {"mse_reduction_pct":checks,"tasks":120,"centers":30}


def verify_c():
    cols = ["stage","slug","budget"]
    c = read("C_TIMING_RAW.csv").set_index(cols,verify_integrity=True)
    z = read("C_ZERO256_RAW.csv").set_index(cols,verify_integrity=True)
    refs = read("C_FROZEN_SELECTORS.csv").set_index(cols,verify_integrity=True)
    cases = read("C_TIMING_CASES.csv")
    original = pd.read_csv(REPO/"code/data/selection_timing.csv")
    k = ["stage","slug","H","K"]
    assert len(cases)==12 and set(map(tuple,cases[k].values))==set(map(tuple,original[k].values))
    assert len(c) == len(z) == len(refs) == 36
    z, refs = z.reindex(c.index),refs.reindex(c.index)
    for estimate, reference in [("zero_step_pick","zero_ref"),("full_val_pick","full_ref"),("msa_pick","msa_ref")]:
        assert (c[estimate] == refs[reference]).all()
    assert (z.pick == refs.zero_ref).all() and (z.n_windows == 256).all()
    summary = read("C_TIMING_SUMMARY.csv").set_index("budget",verify_integrity=True)
    for budget, frozen in summary.iterrows():
        group=c.xs(budget,level="budget")
        assert len(group)==12
        for column in ("zero_step_three_budgets_outer_sec","full_val_three_budgets_outer_sec",
                       "msa_three_budgets_outer_sec","msa_stage_ab_sec","msa_fullbank_vram_mb"):
            near(group[column].mean(), frozen[column+"_mean"])
            near(group[column].std(), frozen[column+"_std"])
    medium=c.xs("medium",level="budget")
    assert medium.full_val_reuse.all() and (medium.full_val_med_adapt_sec==0).all()
    assert all(medium[col].str.fullmatch(r"[a-f0-9]{64}").all()
               for col in ("full_val_state_sha256","spa_state_sha256","zero_u50_state_sha256"))
    selected = {m:medium[f"{m}_three_budgets_outer_sec"] for m in ("msa","full_val","zero_step")}
    selected["zero256"]=z.xs("medium",level="budget").full_three_outer_sec
    values={m:{"mean":float(s.mean()),"sd":float(s.std()),"decision_matches":36} for m,s in selected.items()}
    assert [(f"{a['mean']:.2f}",f"{a['sd']:.2f}") for a in values.values()] == [
        ("109.81","52.82"),("41.32","6.48"),("1.31","0.32"),("0.36","0.16")]
    return {"device":"RTX 3060 Laptop GPU","cases":12,"wall_clock_seconds":values}


def verify_d(cfg):
    d = read("D_UFCG_ROUTING.csv")
    frozen=pd.read_csv(REPO/"code/data/external_deployments.csv.gz")
    assert len(d)==len(frozen)==144 and d.project.nunique()==12
    cols=["project","slug","budget"]
    both=d.merge(frozen,on=cols,validate="one_to_one")
    assert len(both)==144
    for left,right in (("mse_native_channel","MSE_RGMS__SPA"),("mse_orig_full_rows","MSE_RGMS__OutputCalib")):
        for a,b in zip(both[left],both[right]): near(a,b)
    routed=d[(d.family=="GRU") & (d.is_routed_gru==1)]
    peak=cfg["task_D"]["project_prefix_peak_pct"]
    group=routed[routed.proj_prefix_max_pct==peak]
    new, base = group.mse_native_channel, group.mse_orig_full_rows
    assert len(routed)==24 and len(group)==6 and group.project.nunique()==1 and (new>base).all()
    macro=float(100*(new/base-1).mean())
    pooled=float(100*(new.mean()/base.mean()-1))
    assert f"{macro:.2f}"=="7.50" and f"{pooled:.2f}"=="7.45"
    summary = read("D_UFCG_ROUTING_SUMMARY.csv")
    assert len(summary) == 1
    row = summary.iloc[0]
    assert row.project == group.project.iloc[0] and row.n_routed_gru == row.n_worse == 6
    near(row.mean_deployment_pct_change, macro)
    near(row.pooled_mean_mse_pct_change, pooled)
    return {"project":group.project.iloc[0],"prefix_max_pct":peak,"routed":6,"worse":6,
            "mean_deployment_pct_change":macro,"pooled_mean_mse_pct_change":pooled,
            "native_forward_replay":cfg["task_D"]["physical_forward_replay"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=REPO/"work"/"diagnostics"/"supplementary_checks.json")
    output=parser.parse_args().output
    cfg=json.loads((ROOT/"protocol.json").read_text(encoding="utf-8"))
    verify_source_receipts(cfg)
    result={"A":verify_a(cfg),"B":verify_b(),"C":verify_c(),"D":verify_d(cfg)}
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("Supplementary diagnostic verification PASS (A, B, C, D).")


if __name__=="__main__":
    main()

