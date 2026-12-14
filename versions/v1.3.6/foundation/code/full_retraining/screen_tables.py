"""Report bank membership and smaller-group evidence from newly run screening."""
from common import *
from collections import Counter

def render():
    out=OUT/'tables';out.mkdir(parents=True,exist_ok=True);bank=read(OUT/'screening/B_bank.json');ref=bank['reference'];ids=bank['retained']
    assert read(OUT/'screening/comparison.json')['bank_match']
    lines=[r'\begin{center}\begin{minipage}{\linewidth}\centering',r'\captionof{table}{Retained source checkpoints and group-B evidence.}\label{tab:sup_bank}',r'\supptablefont\setlength{\tabcolsep}{4.2pt}',r'\begin{tabular}{llrrrr}',r'\toprule',r'ID & Architecture & Check wins & Val. wins & \shortstack[r]{Parameters\\$H=1/4$} & \shortstack[r]{Est. operations ($10^6$)\\per forecast ($H=1/4$)}\\\midrule']
    for i in ids:
        r=bank['counts'][str(i)];p,o=PROFILE[1,i];p4,o4=PROFILE[4,i];name=rt.ARCH[i].arch_key.replace('_',r'\_')
        lines.append(f"A{i} & {name} & {r['check_wins']} & {r['validation_wins']} & {p:,} / {p4:,} & {o/1e6:.3f} / {o4/1e6:.3f}"+r'\\')
    lines.extend([r'\bottomrule\end{tabular}',r'\end{minipage}\end{center}']);(out/'sup_bank.tex').write_text('\n'.join(lines)+'\n')
    cases_by_slug={c['slug']:c for c in cases('B')};vms=sorted({c['VM'] for c in cases_by_slug.values()},key=lambda x:int(x.split(':')[-1]));assert len(vms)==20
    def members(group):
        rows=[r for r in bank['decisions'] if cases_by_slug[r['slug']]['VM'] in group];keep={ref}
        for key in ('check_point','validation_point'):keep|={i for i,n in Counter(r[key] for r in rows if r[key] is not None).items() if n>=2}
        return keep
    assert members(vms)==set(ids);counts=[len(members(group)) for group in np.array_split(vms,3)]
    text=f'As a check on how much evidence a smaller screening group supplies, we sorted the 20 group-B VMs by identifier and split them into groups of seven, seven, and six. Applying the same two-point requirement to these groups gave {counts[0]}, {counts[1]}, and {counts[2]} retained models, respectively, including A{ref}. The full group retained {len(ids)}. These counts describe screening only.'
    (out/'sup_b_subsets_text.tex').write_text(text+'\n');write(OUT/'publication_data/screening_subsets.json',dict(reference=ref,retained=ids,subset_counts=counts,subset_sizes=[7,7,6]))

if __name__=='__main__':render()
