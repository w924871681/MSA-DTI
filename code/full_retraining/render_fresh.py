"""Apply the author-confirmed figure styles to this run's new publication data."""
from common import *
import argparse,ast,csv,importlib.util,subprocess
import pandas as pd
DATA=OUT/'publication_data';FIG=OUT/'figures';PLOT=PACKAGE/'paper_figures'
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'mplconfig'))

def load(name,path):
    sys.path.insert(0,str(path.parent));spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class FreshData:
    def open(self,name):
        p=(DATA/Path(name).name).resolve();assert p.parent==DATA.resolve();return p.open('rb')

def prepare_plot_inputs():
    receipt=read(OUT/'publication_data_receipt.json')
    assert receipt['frozen_results_used_as_inputs'] is False
    for name,digest in receipt['files'].items():assert file_hash(DATA/name)==digest
    extraction=load('fresh_extract',PLOT/'src/manuscript/extract_values.py');archive=FreshData()
    extraction.medium_errors(archive).to_csv(DATA/'medium_errors_x1000.csv',index=False)
    extraction.risk_estimates(archive).to_csv(DATA/'normalized_risk.csv',index=False)
    pairs=load('fresh_pairs',PLOT/'src/manuscript/collect_adaptation_pairs.py')
    azure=pairs.collect(archive,'deployment_events_720.csv.gz','stage','azure','VM','Azure',30)
    ufcg=pairs.collect(archive,'external_deployments.csv.gz','cohort','ufcg','project','UFCG',12)
    pd.concat([azure,ufcg],ignore_index=True).to_csv(DATA/'adaptation_pairs.csv',index=False)

def bitbrains():
    m=load('fresh_bitbrains',PLOT/'src/bitbrains/plot_bitbrains.py')
    for key,value in list(vars(m).items()):
        if key.startswith('SRC_') and isinstance(value,Path):setattr(m,key,DATA/value.name)
    return m

def manuscript():
    from matplotlib import font_manager
    for font in sorted((PLOT/'fonts/liberation').glob('*.ttf')):font_manager.fontManager.addfont(str(font))
    path=PLOT/'src/manuscript/plot_figures.py';m=load('fresh_manuscript',path)
    tree=ast.parse(path.read_text());styles=[n for n in ast.walk(tree) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='mpl.rcParams.update'];assert len(styles)==1
    exec(compile(ast.Module(body=styles,type_ignores=[]),str(path),'exec'),m.__dict__)
    def records(name):
        with (DATA/name).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
    m.read_records=records;return m

def render(fig):
    FIG.mkdir(parents=True,exist_ok=True)
    if fig=='5':manuscript().main_comparison(FIG)
    elif fig=='6':
        adapter=load('fresh_fig6_readability',PACKAGE/'src/plot_fig6_readability.py');adapter.load_source=bitbrains
        canvas,check=adapter.make_figure();canvas.savefig(FIG/'fig6_paired_reliability.pdf',metadata={'CreationDate':None,'ModDate':None});canvas.savefig(FIG/'fig6_preview.png',dpi=200)
        write(FIG/'fig6_artist_audit.json',check)
    elif fig=='7':bitbrains().build_fig7_forest(FIG)
    elif fig=='8':bitbrains().build_fig8_budget_feasibility(FIG)
    elif fig=='9':
        m=manuscript();m.bitbrains_ablation(FIG,m.get_risk())
    elif fig=='10':
        from matplotlib import font_manager
        for font in sorted((PLOT/'fonts/liberation').glob('*.ttf')):font_manager.fontManager.addfont(str(font))
        m=load('fresh_external',PLOT/'src/manuscript/plot_adaptation_pairs.py');m.HERE=DATA;m.render_adaptation_figure(FIG/'fig10_external_adaptation.pdf')
    elif fig=='S3':
        import latency_figure
        latency_figure.hardware()
    else:
        m=load('fresh_tables',CODE/'plotting/generate_paper_assets.py')
        for key,value in list(vars(m).items()):
            if key.startswith('SRC_') and isinstance(value,Path):setattr(m,key,DATA/value.name)
        m.OUT_ROOT=OUT/'paper';m.OUT_DATA=OUT/'table_audit';m.TAB_DIRS=[OUT/'tables'];m.FIG_DIRS=[FIG]
        original_write=m.write_table_all
        def write_current_table(name,text):
            if name=='table4_feasibility_cost.tex':
                text=text.replace('Isolated single-center onboarding cost and deployed inference latency measured on a dedicated Tesla V100S-32GB GPU and single-thread CPU',
                    'Remeasured single-center onboarding segments and deployed inference latency on the current Tesla V100S-32GB GPU and single-thread CPU. Exclusive GPU ownership is not claimed')
            original_write(name,text)
        m.write_table_all=write_current_table
        m.build_tables()
        import supp_tables
        supp_tables.sensitivity_tables()
        import screen_tables
        screen_tables.render()
        import coupling_tables
        coupling_tables.render()

def verify_pdfs():
    import fitz
    result=[]
    for p in sorted(FIG.glob('*.pdf')):
        with fitz.open(p) as doc:
            assert len(doc)==1
            page=doc[0];width,height=[v*25.4/72 for v in (page.rect.width,page.rect.height)];assert abs(width-164)<.02
            page.get_pixmap(matrix=fitz.Matrix(2,2),alpha=False).save(FIG/(p.stem+'_preview.png'))
            result.append(dict(file=p.name,sha256=file_hash(p),width_mm=width,height_mm=height,image_objects=len(page.get_images()),text=page.get_text()))
    write(FIG/'pdf_properties.json',dict(status='GENERATED_REQUIRES_VISUAL_REVIEW',figures=result,data_receipt_sha256=file_hash(OUT/'publication_data_receipt.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--only');a=p.parse_args()
    if a.only:render(a.only)
    else:
        prepare_plot_inputs()
        for figure in ('5','6','7','8','9','10','S3','tables'):subprocess.run([sys.executable,'-B',__file__,'--only',figure],check=True)
        verify_pdfs()
