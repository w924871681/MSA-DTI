"""Verify the final article-to-artifact mapping and export its exact figure/table sources."""
from pathlib import Path
import argparse
import json
import re
import shutil

import fitz
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MANUSCRIPT = ROOT / "manuscript"
SOURCE = MANUSCRIPT / "latex"
DATA = ROOT / "code" / "data"
OUTPUT = ROOT / "work" / "paper"
LINK = "https://github.com/w924871681/MSA-DTI"


def contents(path):
    return path.read_text(encoding="utf-8")


def rows(name, directory=SOURCE / "tables"):
    """Extract LaTeX row cells for the checked, fixed table layouts."""
    result = []
    for line in contents(directory / name).splitlines():
        if "&" in line and line.rstrip().endswith(r"\\"):
            cells = [re.sub(r"\\textbf\{([^{}]*)\}", r"\1", c).strip()
                     for c in line.rstrip()[:-2].split("&")]
            result.append(cells)
    return result


def num(cell):
    return re.findall(r"[-+]?(?:\d+(?:\.\d+)?)(?:[eE][-+]?\d+)?", cell)


def check_values(actual, expected):
    assert len(actual) == len(expected), (actual, expected)
    for a, b in zip(actual, expected):
        assert abs(float(a)-float(b)) < 1e-9, (actual, expected)


def verify_setup_counts():
    setup = rows("table1_setup.tex")[1:]
    assert len(setup) == 8
    source = json.loads(contents(ROOT / "code/native/protocol/source_development.json"))
    assert sum(m["group"] == "source" for m in source["machines"]) == int(num(setup[0][2])[0]) == 20
    for row, stage in zip(setup[1:7], ["A", "B", "C", "D", "E", "azure"]):
        filename = "tasks.json" if stage == "A" else "cases.json"
        cases = json.loads(contents(ROOT / "code/protocol" / stage / filename))
        if isinstance(cases, dict): cases = cases["cases"]
        assert len(cases) == int(num(row[2])[1])
        assert len(cases) // 4 == int(num(row[2])[0])
    ufcg = pd.read_csv(ROOT / "code/protocol/ufcg_cases.csv")
    ufcg = ufcg[(ufcg["cohort"] == "ufcg") & ufcg["eligible"]]
    assert len(ufcg) == int(num(setup[7][2])[1]) == 48
    assert ufcg["project"].nunique() == int(num(setup[7][2])[0]) == 12


def verify_supplementary_tables():
    diag = ROOT / "diagnostics" / "data"
    chronology = pd.read_csv(diag / "D_SUPPORT_CHRONOLOGY.csv")
    expected = [[str(row.H), str(row.K), row.val_origins.replace("..","--"),
                 str(row.val_windows_nominal), str(row.t_dec), row.forecast_origins.replace("..","--")]
                for row in chronology.itertuples()]
    assert rows("sup_windows.tex") == expected
    bank = json.loads(contents(DATA / "budget_resource_profiles.json"))
    bank_rows = rows("sup_bank.tex")
    assert len(bank_rows)==19 and {r[0][1:] for r in bank_rows} == set(bank["1"]) == set(bank["4"])
    for r in bank_rows:
        key=r[0][1:]
        check_values(num(r[-2].replace(",","")), [bank[h][key]["parameters"] for h in ("1","4")])
        check_values(num(r[-1]), [f"{bank[h][key]['operations']/1e6:.3f}" for h in ("1","4")])

    matrix=pd.read_csv(DATA / "coupling_matrix_risk.csv").set_index(["selector","instantiation"])
    selectors=("RA","ZeroStep","MSA","FullVal","NTK","Pair","RGMS")
    stages=("StandardFT","EarlyAdapt","OutputCalib","ExternalBypass","SPA")
    coupling_rows = rows("art_table_supp_7x6_coupling.tex")[1:]
    assert len(coupling_rows)==len(selectors)
    for row, sel in zip(coupling_rows, selectors):
        x=[matrix.loc[(sel,stage),"dev_risk"] for stage in stages]
        check_values(sum((num(c) for c in row[1:]),[]),
                     [f"{v:.4f}" for v in x]+[f"{100*(x[-1]/x[0]-1):.1f}"])

    info = json.loads(contents(DATA / "sensitivity_summary.json"))
    hist = rows("art_table_supp_hist_sensitivity.tex")[1:]
    assert len(hist)==len(info["hist_sensitivity"])==5
    for row, item in zip(hist,info["hist_sensitivity"]):
        assert int(num(row[0])[0])==item["n_hist"]
        for k,cell in zip(("E_risk","A_risk","dev_risk","E_med_mse"),row[1:]):
            digits=3 if k=="E_med_mse" else 4
            actual=num(cell)
            assert len(actual)==(2 if item["runs"]>1 else 1)
            check_values(actual,[f"{n:.{digits}f}" for n in item[k][:len(actual)]])
    caps=rows("art_table_supp_single_cap.tex")[1:]
    assert len(caps)==len(info["single_cap"])==9
    for row,item in zip(caps,info["single_cap"]):
        assert row[:2]==[item["budget"],item["mode"]]
        check_values(sum((num(c) for c in row[2:]),[]),
                     [item["feas"],item["compliant"],120,item["viol_p"],item["viol_f"],item["changed"],f"{item['mse']:.3f}"])
    routing=rows("art_table_supp_routing_fidelity.tex")
    for row, item in zip(routing[1:4],info["family_fidelity"]):
        assert row[0]==item["family"]
        check_values(sum((num(c) for c in row[1:]),[]),
                     [item["n_geom"],f"{item['med_route_mse']:.2e}",f"{item['max_route_mse']:.2e}",
                      item["n_phys"],item["bitwise"],item["n_phys"]])
    assert len(routing[5:])==len(info["channel_criteria"])==5
    for row,item in zip(routing[5:],info["channel_criteria"]):
        assert row[0]==item["label"]
        check_values(sum((num(c) for c in row[1:4]),[]),
                     [f"{item['ctrl_risk']:.4f}",f"{item['ours_risk']:.4f}",f"{item['gain_pct']:.2f}"])
        check_values(num(row[4])[-2:],[f"{item['lo']:.2f}",f"{item['hi']:.2f}"])

    u = pd.read_csv(DATA / "external_deployments.csv.gz")
    order=("NTKQ","ZeroStep","MSA","FullVal","NTKP","PairKNN","RGMS")
    ufcg_t = rows("art_table_supp_ufcg_selectors.tex")[1:]
    assert len(u)==144 and u.project.nunique()==12 and set(u.cohort)=={"ufcg"} and len(ufcg_t)==7
    for row,selector in zip(ufcg_t,order):
        means=[u[f"{selector}__{stage}"].mean() for stage in ("StandardFT","OutputCalib","SPA")]
        check_values(sum((num(c) for c in row[1:]),[]),
                     [f"{v:.4f}" for v in means]+[f"{100*(means[-1]/means[0]-1):.1f}"])


def verify_recomputed_tables():
    """Compare numerical cells after the manuscript's copy editing and LaTeX formatting."""
    folder=OUTPUT/"recomputed_tables"
    names={
        "table1_setup.tex","table2_baselines.tex","table4_feasibility_cost.tex",
        "table5_ablation.tex","table6_external.tex","art_table_supp_3budgets_azure.tex",
        "art_table_supp_3budgets_bitbrains.tex","art_table_supp_ablation_azure.tex",
    }
    def numerical_rows(rs):
        return [[c for c in (x.replace(r"\%","%") for x in row[1:])
                 if re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+|%|/\d+)?|--|N/F",c)]
                for row in rs]
    for name in names:
        assert numerical_rows(rows(name,folder))==numerical_rows(rows(name)),name


def verify_manifest(export):
    main, supp = (contents(SOURCE / f"{doc}.tex") for doc in ("main","supplementary"))
    assert main.count(LINK)==2
    main_figs = [f"fig{i}.pdf" for i in range(1, 5)] + re.findall(r"\\experimentfig\{([^#}]+\.pdf)\}",main)
    assert all(re.search(r"\{"+re.escape(name)+r"\}",main) for name in main_figs)
    supp_figs = [name+".pdf" for name in re.findall(r"\\suppfig\{([^#}]+)\}",supp)]
    main_tables = [name for name in re.findall(r"\\input\{tables/([^}]+)\}",main)]
    supp_tables = [name for name in re.findall(r"\\input\{tables/([^}]+)\}",supp)
                   if re.search(r"\\(?:captionof\{table\}|begin\{table\})", contents(SOURCE/"tables"/name))]
    assert (len(main_figs),len(main_tables),len(supp_figs),len(supp_tables))==(10,5,2,10)
    assert supp_tables[-1]=="art_table_supp_ufcg_selectors.tex"
    for n in main_figs+supp_figs:
        p=SOURCE/"figures"/n
        assert p.read_bytes()==(ROOT/"paper_figures"/"reference"/"figures"/n).read_bytes()
    for doc, num_pages in (("main",19),("supplementary",11)):
        with fitz.open(SOURCE/f"{doc}.pdf") as f:
            assert f.page_count==num_pages and not f.is_encrypted
            if doc=="supplementary":
                text=" ".join(" ".join(p.get_text().split()) for p in f)
                assert re.search(r"Table S10[.: ]+Selection and adaptation coupling on UFCG",text)
    if export:
        dest=OUTPUT/"article_assets"
        for folder,names in (("figures",main_figs+supp_figs),("tables",main_tables+supp_tables)):
            (dest/folder).mkdir(parents=True,exist_ok=True)
            for name in names:
                shutil.copyfile(SOURCE/folder/name,dest/folder/name)
        mapping = dict(main_figures={str(i):v for i,v in enumerate(main_figs,1)},
                       main_tables={str(i):v for i,v in enumerate(main_tables,1)},
                       supplement_figures={f"S{i}":v for i,v in enumerate(supp_figs,1)},
                       supplement_tables={f"S{i}":v for i,v in enumerate(supp_tables,1)})
        (dest/"asset_map.json").write_text(json.dumps(mapping,indent=2)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export",action="store_true")
    args=parser.parse_args()
    verify_manifest(args.export)
    verify_setup_counts()
    verify_supplementary_tables()
    if args.export:
        verify_recomputed_tables()
    print("Publication mapping PASS: main 10 figures and 5 tables, supplement 2 figures and 10 tables.")


if __name__ == "__main__":
    main()

