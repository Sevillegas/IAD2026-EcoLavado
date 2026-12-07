"""Ejecución independiente del análisis AHP y exportación reproducible."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ecolavado.data import ROOT, load_inputs
from ecolavado.ahp import (load_pairwise, compute_weights, weight_details,
                            alternative_priorities, alternative_matrices, rank_ahp)


def generate_ahp_outputs(root=ROOT):
    root=Path(root); out=root/'outputs'/'p2'; out.mkdir(parents=True,exist_ok=True)
    p1,directions=load_inputs(root/'data')
    config=root/'data'/'ahp_pairwise.json'
    pairwise=load_pairwise(config)
    weights=compute_weights(pairwise)
    _,local,diagnostics=weight_details(pairwise)
    priorities=alternative_priorities(p1,directions)
    ranking=rank_ahp(p1,weights,directions)
    contributions=priorities.mul(weights,axis='columns')
    for name,table,index in [('weights',weights,True),('local_weights',local,False),('consistency',diagnostics,False),('ahp_priorities',priorities,True),('ahp_ranking',ranking,False),('ahp_contributions',contributions,True)]:
        table.to_csv(out/f'{name}.csv',index=index,float_format='%.17g',lineterminator='\n')
    (out/'pairwise.json').write_text(config.read_text(encoding='utf-8-sig'),encoding='utf-8')
    matrices=alternative_matrices(p1,directions)
    (out/'alternative_pairwise.json').write_text(json.dumps({'ids':p1.index.tolist(),'matrices':{z:a.to_numpy().tolist() for z,a in matrices.items()}},indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(9,4.8)); colors=['#486b9c']*2+['#8a78ae']*2+['#367d71']*2
    bars=ax.bar(weights.index,weights*100,color=colors); ax.bar_label(bars,fmt='%.2f%%',padding=3)
    ax.set_ylim(0,max(weights*100)*1.22); ax.set_ylabel('Peso global (%)'); ax.set_title('EcoLavado | Preferencias del hogar (supuestas)',loc='left',fontweight='bold'); ax.spines[['top','right']].set_visible(False); fig.tight_layout(); fig.savefig(out/'weights.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.8)); r=ranking.sort_values('rank',ascending=False); bars=ax.barh(r.id,r.score,color=['#367d71' if k==1 else '#92a4b7' for k in r['rank']]); ax.bar_label(bars,fmt='%.4f',padding=4); ax.set_xlim(0,r.score.max()*1.25); ax.set_xlabel('Prioridad global AHP (mayor es mejor)'); ax.set_title('EcoLavado | Ranking AHP de referencia',loc='left',fontweight='bold'); ax.spines[['top','right']].set_visible(False); fig.tight_layout(); fig.savefig(out/'ahp_ranking.png',dpi=150); plt.close(fig)
    return weights,diagnostics,ranking

if __name__=='__main__':
    weights, diagnostics, ranking=generate_ahp_outputs()
    print('Pesos globales:\n',weights.to_string()); print('\nConsistencia:\n',diagnostics.to_string(index=False)); print('\nRanking AHP:\n',ranking.to_string(index=False)); print('\nAHP: resultados y figuras generados correctamente.')
