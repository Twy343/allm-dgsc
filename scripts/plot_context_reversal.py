"""Plot the observed answers and entropy of the registered context-reversal case."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    root=parser.parse_args().archive
    fig,axes=plt.subplots(2,1,figsize=(10,6.8),sharex=True,
                          gridspec_kw={'height_ratios':[1.1,1]})
    styles={'hold_new':('Keep updated context','#333333','-'),
            'rebind_same_new':('Rebind identical context','#8d5ca6',':'),
            'revert_old_reuse':('Revert context; retain SC','#1672b8','-'),
            'revert_old_reset':('Revert context; reset SC once','#d36b17','-')}
    for name,(label,color,line) in styles.items():
        p=root/'branches'/name
        meta=json.loads((p/'branch.json').read_text(encoding='utf-8'))
        with (p/'semantic_steps.csv').open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        x=[int(r['completed_step']) for r in rows]
        # Unparseable states remain gaps; never interpolate a missing answer.
        y=[float(json.loads(r['answer_json'])) if r['parseable']=='True' else float('nan') for r in rows]
        axes[0].plot(x,y,label=label,color=color,ls=line,marker='o',ms=3,lw=1.6)
        with (p/meta['steps_csv']).open(encoding='utf-8-sig',newline='') as f:
            steps=list(csv.DictReader(f))
        axes[1].plot([int(r['step_number']) for r in steps],
                     [float(r['mean_entropy']) for r in steps],color=color,ls=line,lw=1.7)
    for ax in axes:
        ax.axvline(10.5,color='#9b3333',ls='--',lw=1)
        ax.axvline(17.5,color='#777777',ls='--',lw=1)
        ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set(ylabel='Extracted answer',title='GSM480: revise during generation, then revise again',ylim=(0,14))
    axes[0].legend(fontsize=8,loc='lower left')
    axes[0].text(10.7,13.6,'Blue 4 → 8',fontsize=8,color='#9b3333')
    axes[0].text(17.7,13.6,'Rebind / revert after correct 13',fontsize=8)
    axes[1].set(yscale='log',ylabel='Mean raw-canvas entropy (nats)',xlabel='Completed denoising step')
    fig.text(.5,.02,'One prompt/seed, four restored branches. Gaps are unparseable answers; curves end at native focal stopping.\n'
             'Identical-context rebind matches the hold control exactly. Reset applies only at the second update.',
             ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.065,1,1))
    dest=root/'figures';dest.mkdir(exist_ok=True)
    fig.savefig(dest/'continuous_revision.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':main()
