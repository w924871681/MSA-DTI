"""Original supplementary table formatting over new training/evaluation results."""
from common import *
def write_supp_table(name,text):
    p=OUT/'tables'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='utf-8')
def sensitivity_tables():
    data=read(OUT/'publication_data/sensitivity_summary.json')
    hist_results=data['hist_sensitivity'];cap_rows=data['single_cap'];fam_rows=data['family_fidelity'];crit_rows=data['channel_criteria']
    h_lines = ['\\begin{table}[!htbp]', '\\centering', '\\supptablefont', '\\setlength{\\tabcolsep}{4.8pt}', '\\caption{Sensitivity to the number of historical centers.}', '\\label{tab:supp_hist_sensitivity}', '\\begin{tabular}{l rrrr}', '\\toprule', 'Historical Centers $|\\mathcal{V}_{\\mathrm{hist}}|$ & Bitbrains E Risk & Azure Risk & Combined Risk & E Med.\\ MSE ($\\times 10^{-3}$) \\\\', '\\midrule']
    for r in hist_results:
        nh = r['n_hist']
        if nh == 0:
            lab = '0 (Refreshed-Val)'
        elif nh == 20:
            lab = '\\textbf{20 (Full Group C, frozen)}'
        else:
            lab = f'{nh} (5 random subsets)'

        def fm(pair, dec=4):
            m, s = pair
            if nh in (0, 20):
                st = f'{m:.{dec}f}'
                return f'\\textbf{{{st}}}' if nh == 20 else st
            return f'{m:.{dec}f} $\\pm$ {s:.{dec}f}'
        h_lines.append(f"{lab} & {fm(r['E_risk'])} & {fm(r['A_risk'])} & {fm(r['dev_risk'])} & {fm(r['E_med_mse'], 3)} \\\\")
    h_lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}', '']
    write_supp_table('art_table_supp_hist_sensitivity.tex', '\n'.join(h_lines))

    c_lines = ['\\begin{table}[!htbp]', '\\centering', '\\supptablefont', '\\setlength{\\tabcolsep}{4.4pt}', '\\caption{Effect of individual deployment limits on Bitbrains E.}', '\\label{tab:supp_single_cap}', '\\begin{tabular}{ll r r r r r}', '\\toprule', 'Budget & Enforced Constraint & Feas.\\ Cand. & Compliant (Both) & Param / Ops Viol. & Changed Tasks & MSE \\\\', '\\midrule']
    for i, r in enumerate(cap_rows):
        if i in (3, 6):
            c_lines.append('\\midrule')
        is_both = r['mode'] == 'Both limits'
        b0, b1 = ('\\textbf{', '}') if is_both else ('', '')
        c_lines.append(f"{b0}{r['budget']}{b1} & {b0}{r['mode']}{b1} & {b0}{r['feas']}{b1} & {b0}{r['compliant']}/120{b1} & {b0}{r['viol_p']} / {r['viol_f']}{b1} & {b0}{r['changed']}{b1} & {b0}{r['mse']:.3f}{b1} \\\\")
    c_lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}', '']
    write_supp_table('art_table_supp_single_cap.tex', '\n'.join(c_lines))

    r_lines = ['\\begin{table}[!htbp]', '\\centering', '\\supptablefont', '\\setlength{\\tabcolsep}{3.6pt}', '\\caption{Routing fidelity and channel selection controls.}', '\\label{tab:supp_routing_fidelity}', '\\begin{tabular}{l r rrrr}', '\\toprule', '\\multicolumn{6}{l}{\\textbf{(a) Per-family routing MSE and bit-exact physical forward checks}} \\\\', '\\midrule', 'Family & States & Med.\\ Route MSE & Max Route MSE & Deployed & Bit-Exact \\\\', '\\midrule']
    for fr in fam_rows:
        r_lines.append(f"{fr['family']} & {fr['n_geom']} & {fr['med_route_mse']:.2e} & {fr['max_route_mse']:.2e} & {fr['n_phys']} & {fr['bitwise']}/{fr['n_phys']} \\\\")
    r_lines += ['\\midrule', '\\multicolumn{6}{l}{\\textbf{(b) Channel-selection and reconstruction controls (720 deployments)}} \\\\', '\\midrule', 'Control Variant & Ctrl.\\ Risk & MSA-DTI & Gain (\\%) & \\multicolumn{2}{r}{95\\% CI (\\%)} \\\\', '\\midrule']
    for cr in crit_rows:
        r_lines.append(f"{cr['label']} & {cr['ctrl_risk']:.4f} & {cr['ours_risk']:.4f} & {cr['gain_pct']:+.2f} & \\multicolumn{{2}}{{r}}{{[{cr['lo']:+.2f}, {cr['hi']:+.2f}]}} \\\\")
    r_lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}', '']
    write_supp_table('art_table_supp_routing_fidelity.tex', '\n'.join(r_lines))
