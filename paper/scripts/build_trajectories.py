"""Reproduce the channel-only trajectories and the separate block experiment."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

base = Path(__file__).resolve().parent
figures = base.parent / 'manuscript/figures'
settings = {'font.family':'DejaVu Sans', 'font.size':7.3, 'axes.titlesize':8,
            'axes.spines.top':False, 'axes.spines.right':False, 'pdf.fonttype':42,
            'axes.linewidth':.6, 'xtick.labelsize':6.8, 'ytick.labelsize':6.8}

def data(name):
    with (base/'measurements'/name).open() as f:
        return list(csv.DictReader(f))

def save(fig, name):
    fig.savefig(figures/(name+'.pdf'), metadata={'CreationDate':None,'ModDate':None})
    if name == 'additional_pruning_trajectories':
        fig.savefig(figures/(name+'.png'), dpi=400)
    plt.close(fig)

@plt.rc_context(settings)
def draw_channels(rows):
    fig, axs = plt.subplots(1,2,figsize=(3.38,1.99))
    fig.subplots_adjust(bottom=.39,top=.88,left=.102,right=.975,wspace=.31)
    for i,ax in enumerate(axs):
        mobile = i == 0
        model = 'mobilenetv2' if mobile else 'resnet50'
        ax.set_title('(a) MobileNetV2' if mobile else '(b) ResNet-50')
        groups = [('iterative','Iterative','#0072B2'),('one_pass','One pass','#D55E00')] if mobile else [
            ('threshold_0.7',r'$\tau=0.7$','#0072B2'),('threshold_0.1',r'$\tau=0.1$','#008764'),
            ('budget_0.05',r'$\rho=0.05$','#B65594')]
        for series,label,color in groups:
            pts = sorted((r for r in rows if r['model']==model and r['series']==series),
                          key=lambda r:int(r['source_cycle'] or 9))
            assert len(pts) == (7 if series=='one_pass' else 10)
            x=[int(r['parameters'])/1e6 for r in pts]
            y=[100*float(r['test_accuracy']) for r in pts]
            if series=='one_pass':
                ax.scatter(x,y,label=label,color=color,marker='x',s=12,linewidth=.9)
            else:
                ax.plot(x,y,'o-',markersize=2.45,lw=.85,color=color,label=label)
                ax.scatter(x[-1],y[-1],color=color,s=12,marker='s',zorder=4)
        ax.margins(x=.085,y=.1)
        ax.grid(alpha=.22,lw=.55)
        ax.set_xlabel('Parameters (M)',labelpad=1.5)
        ax.tick_params(pad=1.5,length=2)
        ax.yaxis.set_major_locator(MaxNLocator(4,integer=True))
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.29),frameon=False,
                  fontsize=6.9,labelspacing=.12,handletextpad=.45,handlelength=1.55)
    axs[0].set_ylabel('Test accuracy (%)',labelpad=1)
    save(fig,'additional_pruning_trajectories')

@plt.rc_context(settings)
def draw_blocks():
    pts=data('block-checkpoints.csv')
    assert [r['cycle'] for r in pts]==['1','2','3','Final']
    x=range(4)
    fig,axs=plt.subplots(1,2,figsize=(3.35,1.46))
    fig.subplots_adjust(left=.085,right=.97,bottom=.22,top=.8,wspace=.4)
    for ax,y,title,color,ticks,ylim in [
        (axs[0],[int(r['parameters'])/1e6 for r in pts],'Parameters (M)','#0072B2',[15,16,17,18,19],(14.85,19.37)),
        (axs[1],[float(r['test_pct']) for r in pts],'Test accuracy (%)','#B95513',[92.8,93.0,93.2],(92.72,93.35))]:
        ax.set_axisbelow(True)
        ax.plot(x,y,'o-',lw=1.15,ms=3.5,color=color)
        ax.set_xticks(list(x),['1','2','3','Final'])
        ax.set_yticks(ticks)
        ax.set_ylim(ylim)
        ax.set_xlim(-.18,3.31)
        ax.set_title(title,pad=4)
        ax.grid(axis='y',color='#d5dbe2',lw=.58)
        ax.tick_params(length=2,pad=2)
    save(fig,'resnet_block_pruning')
    with (figures.parent/'generated/block_rows.tex').open('w') as f:
        print(r"\newcommand{\BlockRows}{%",file=f)
        for r in pts:
            cells = [r['cycle'], f"{int(r['parameters'])/1e6:.3f}", f"{2*int(r['macs'])/1e9:.3f}",
                     f"{float(r['test_pct']):.2f}"]
            print(' & '.join(cells),r'\\',file=f)
        print("}",file=f)

if __name__=='__main__':
    draw_channels(data('channel-series.csv'))
    draw_blocks()
