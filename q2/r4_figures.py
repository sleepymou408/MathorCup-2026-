"""Assemble the eight vector PDFs, inspect their objects, and render one preview per page."""
import argparse
import csv
import subprocess
from pathlib import Path
import pymupdf
from PIL import Image
from shared.contract_config import OUTPUT_Q2_DIR

def run(q1):
    q=OUTPUT_Q2_DIR
    directory=q/'round4'
    figures=[
        (q1/'outputs/q1','fig3_q1_shap_mediation_kaggle','Q1 预测与归因'),
        (q1/'outputs/q1','fig4_q1_counterfactual_radar','Q1 配方与四族裁判'),
        (q,'fig5_q2_architecture','Q2 训练与校准'),
        (q,'fig6_q2_pdr_ablation','Q2 缺失率与模型对照'),
        (q,'fig7_q2_conformal_dashboard','Q2 共形区间与分流'),
        (q,'round2_industrial_stress','Q2 仪器失效与人工复核'),
        (directory/'cross','cross_risk','两代配方与两代模型留一对照'),
        (directory,'cost_and_safety','校准宽度、集合和绿灯安全')]
    preview=q/'_round4/visual'
    preview.mkdir(exist_ok=True,parents=True)
    doc=pymupdf.open()
    rows=[]
    for page,(folder,stem,title) in enumerate(figures,1):
        with pymupdf.open(folder/(stem+'.pdf')) as one, Image.open(folder/(stem+'.png')) as im:
            assert len(one)==1
            first=one[0]
            dpi=im.info.get('dpi',(0,0))
            draws=len(first.get_drawings());fonts=len(first.get_fonts());images=len(first.get_images())
            assert min(dpi)>299 and min(im.size)>1000 and draws>0 and fonts>0 and images==0,(stem,dpi,draws,fonts,images)
            rows.append(dict(page=page,figure=stem,px_width=im.width,px_height=im.height,dpi_x=dpi[0],dpi_y=dpi[1],
                vector_paths=draws,font_objects=fonts,raster_images=images))
            doc.insert_pdf(one)
    doc.set_toc([[1,t,k] for k,(_,_,t) in enumerate(figures,1)])
    atlas=directory/'figures.pdf'
    doc.save(atlas,garbage=4,deflate=True)
    doc.close()
    with pymupdf.open(atlas) as audit:
        assert len(audit)==len(figures) and len(audit.get_toc())==len(figures)
    with (directory/'figure_objects.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    subprocess.run(['pdftoppm','-scale-to','1100','-png',str(atlas),str(preview/'atlas')],check=True)
    print('Verified and rendered',len(figures),'vector pages and matching 300 dpi PNGs.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--q1-root',type=Path,required=True);run(p.parse_args().q1_root)
