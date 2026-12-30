"""Optional report figures. Matplotlib is not required for training."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from verify import rows

def main(src,out):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((s for s in ['Noto Sans CJK SC','Noto Sans CJK JP','Microsoft YaHei','SimHei','PingFang SC'] if s in fonts),None)
    def label(cn,en): return cn if font else en
    plt.rcParams.update({'font.family':font or 'DejaVu Sans','font.size':10.5,
                         'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,
                         'axes.edgecolor':'#9EADB7','xtick.color':'#243E50','ytick.color':'#243E50',
                         'axes.labelcolor':'#193647','text.color':'#193647'})
    out.mkdir(parents=True,exist_ok=True)
    data=rows(src,'trajectory')
    colors=['#1769A2','#C75827','#117A70']
    fig,ax=plt.subplots(figsize=(7.05,2.65))
    x=sorted({int(r['round']) for r in data})
    ax.grid(axis='y',color='#DEEAED',lw=.8)
    for i,(field,name) in enumerate([('gate_J',label('选择集','Selection')),('J',label('独立测试集','Test'))]):
        y=np.array([np.mean([r[field] for r in data if r['round']==t]) for t in x])
        ax.plot(x,y,marker='os'[i],color=colors[i],lw=2,ms=5,label=name)
        ax.annotate(f'{y[-1]:.4f}',(x[-1],y[-1]),xytext=(6,0),textcoords='offset points',
                    ha='left',va='center',color=colors[i],fontweight='bold')
    ax.set(xlim=(-.16,max(x)+1.14),xticks=x,xlabel=label('闭环轮次（0 为预训练后）','Round (0 = warm start)'),ylabel=label('平均效用 J','Mean utility J'))
    ax.margins(y=.15)
    ax.legend(loc='lower right',ncol=2,frameon=False)
    fig.tight_layout(pad=.35)
    fig.savefig(out/'curve.png',dpi=260)
    plt.close(fig)
    table=json.loads((src/'summary.json').read_text())['test']['paired_J']
    names=[label('初始模型','Warm start'),label('固定原比例','Empirical'),label('固定均衡','Balanced'),
           label('错位反馈','Scrambled'),label('固定步长','Fixed step'),label('每轮重置','Reset')]
    keys=['start','empirical','balanced','scramble','fixed_step','reset']
    fig,ax=plt.subplots(figsize=(7.05,2.94))
    ax.axvline(0,ls='--',lw=1.2,color='#556578')
    ax.grid(axis='x',color='#DFE8EB',lw=.7)
    for i,k in enumerate(keys):
        v=table[k]
        d,a,b=[100*v[key] for key in ['diff','lo','hi']]
        c=colors[0 if a>0 else 2]
        ax.errorbar(d,i,xerr=[[d-a],[b-d]],fmt='o',capsize=4,lw=1.9,color=c,ms=6)
        ax.text(1.64,i,f'{d:+.2f}',ha='right',va='center',color=c)
    ax.set(yticks=range(6),yticklabels=names,xlim=(-.57,1.7),xticks=[-.5,0,.5,1,1.5],
           xlabel=label('100 ×（完整闭环 J − 对照 J）','100 × (full J - comparator J)'))
    ax.set_ylim(5.6,-.6)
    fig.tight_layout(pad=.4)
    fig.savefig(out/'effect.png',dpi=260)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',nargs='?',type=Path,default=Path('reference'))
    p.add_argument('out',nargs='?',type=Path,default=Path('figures'))
    a=p.parse_args()
    main(a.src,a.out)
