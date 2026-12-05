"""Plot archived context updates from observed step/token CSVs; no model needed."""
import argparse
import csv
from pathlib import Path
import gzip
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_steps(folder):
    meta=json.loads((folder/'branch.json').read_text(encoding='utf-8'))
    with (folder/meta['steps_csv']).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    args=parser.parse_args();root=args.archive;dest=root/'figures';dest.mkdir(exist_ok=True)
    colors={'unchanged_context':'#333333','prefix_reuse':'#1672b8','prefix_reset':'#d36b17'}
    labels={'unchanged_context':'Unchanged context','prefix_reuse':'Updated context, SC retained','prefix_reset':'Updated context, SC reset'}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(11,4.1),sharey=True)
    for step,ax in zip((5,10),axes,strict=True):
        for condition in colors:
            rows=load_steps(root/'branches'/f'gsm8k480-step{step}-{condition}')
            ax.plot([int(r['step_number']) for r in rows],[float(r['mean_entropy']) for r in rows],
                    label=labels[condition],color=colors[condition],lw=1.8)
        ax.axvline(step+.5,color='#9b3333',ls='--',lw=1,label='Context update' if step==5 else None)
        ax.set(title=f'Update after step {step}',xlabel='Completed denoising step',yscale='log')
        ax.grid(alpha=.18)
    axes[0].set_ylabel('Mean raw-canvas entropy (nats)')
    axes[0].legend(fontsize=8,loc='upper right')
    fig.suptitle('GSM480: context updates during generation',fontsize=13)
    fig.text(.5,.015,'One prompt and seed; all 256 raw positions. Curves end at the focal sample\'s native adaptive stop.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.045,1,.95));fig.savefig(dest/'math_entropy.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(9.2,5.7),sharex=True,gridspec_kw={'height_ratios':[2,1]})
    for condition in colors:
        folder=root/'branches'/f'gsm8k480-step10-{condition}'
        meta=json.loads((folder/'branch.json').read_text(encoding='utf-8'))
        with gzip.open(folder/(meta['tokens_csv']+'.gz'),'rt',encoding='utf-8-sig',newline='') as stream:
            rows=[r for r in csv.DictReader(stream) if int(r['canvas_position'])==101 and 8<=int(r['step_number'])<=20]
        x=[int(r['step_number']) for r in rows]
        axes[0].plot(x,[float(r['entropy']) for r in rows],marker='o',ms=3,color=colors[condition],label=labels[condition])
        y=[0 if r['accepted']=='False' else 1 if r['output_token'].strip()=='2' else 2 if r['output_token'].strip()=='4' else 3 for r in rows]
        assert 3 not in y,'Unexpected accepted token; extend the categorical plot explicitly'
        axes[1].step(x,y,where='post',color=colors[condition],lw=1.8)
    for ax in axes:
        ax.axvline(10.5,color='#9b3333',ls='--',lw=1)
        ax.grid(alpha=.18)
    axes[0].set(yscale='log',ylabel='Entropy at position 101 (nats)',title='An accepted arithmetic result is reopened and corrected')
    axes[0].legend(fontsize=8,loc='upper left')
    axes[1].set(yticks=[0,1,2],yticklabels=['Re-noised','Accepted 2','Accepted 4'],xlabel='Completed denoising step')
    axes[1].set_ylim(-.2,2.2)
    fig.text(.5,.015,'Prefix changes after step10. Acceptance/reopening are recorded selection decisions; this is one case, not a population rate.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.045,1,1));fig.savefig(dest/'math_reopening.png',dpi=180);plt.close(fig)


if __name__=='__main__':main()
