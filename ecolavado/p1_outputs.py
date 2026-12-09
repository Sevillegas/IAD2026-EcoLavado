"""Figuras reproducibles: gráficos de P1 y esquema de la app con resultados reales de P2 a P4."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch
import json
from ecolavado.data import load_inputs, ROOT


def generate_figures(root=ROOT):
    root=Path(root); out=root/'outputs/p1'; out.mkdir(parents=True,exist_ok=True)
    p,_=load_inputs(root/'data')
    for col,title,unit,name,scale in [('Z1','Precio de adquisición','Millones COP','price.png',1e6),('Z6','Emisiones operacionales anuales','kg CO₂e/año','emissions.png',1)]:
        fig,ax=plt.subplots(figsize=(7,4)); vals=p[col]/scale
        bars=ax.bar(p.index,vals,color='#287c82'); ax.bar_label(bars,fmt='%.3g',padding=3); ax.set_ylim(0,max(vals)*1.22); ax.set_ylabel(unit); ax.set_title(title,loc='left',weight='bold'); ax.spines[['top','right']].set_visible(False); ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True); fig.text(.12,.015,'Datos sintéticos · Escenario de referencia',fontsize=9); fig.tight_layout(rect=(0,.04,1,1)); fig.savefig(out/name,dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5)); ax.set(xlim=(0,12),ylim=(0,6)); ax.axis('off')
    def node(x,y,w,h,text,fc):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.04',facecolor=fc,edgecolor='#28535b')); ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=11)
    node(3.5,4.8,5,0.7,'Seleccionar lavadora factible','#cce8e6')
    for x,t,a,b in [(0.3,'C1 Economía','Z1 Precio ↓','Z2 Garantía ↑'),(4.3,'C2 Desempeño','Z3 Capacidad ↑','Z4 Ruido ↓'),(8.3,'C3 Ambiente','Z5 Agua ↓','Z6 Emisiones ↓')]:
        ax.plot([6,x+1.7,x+1.7],[4.8,4.3,3.9],color='#78949a'); node(x,3.2,3.4,.7,t,'#e2efef'); ax.plot([x+1.7]*2,[3.2,1.5],color='#78949a'); node(x,2.25,3.4,.65,a,'#f6faf9'); node(x,1.3,3.4,.65,b,'#f6faf9')
    ax.text(6,.6,'Cada subcriterio evalúa A1, A2, A3, A4 y A5 · ↓ minimizar / ↑ maximizar',ha='center',fontsize=10); fig.savefig(out/'hierarchy.png',dpi=180,bbox_inches='tight'); plt.close(fig)


BG, CARD, TEXT, MUTED, ACCENT, LINE = '#eff4f3', 'white', '#16444b', '#5d7a7e', '#287c82', '#a4bcbd'
GOOD, WARM, SOFT = '#287c82', '#d9822b', '#c9d8d8'
NAMES = {'Z1': 'Precio', 'Z2': 'Garantía', 'Z3': 'Capacidad', 'Z4': 'Ruido', 'Z5': 'Agua', 'Z6': 'Emisiones'}


def _read_results(root):
    """Lee los resultados ya generados por P2, P3 y P4. Falla si falta alguno."""
    root = Path(root)
    files = {'weights': 'outputs/p2/weights.csv', 'ahp': 'outputs/p2/ahp_ranking.csv',
             'contrib': 'outputs/p2/ahp_contributions.csv', 'comp': 'outputs/p3/comparison.csv',
             'wins': 'outputs/p4/wins.csv', 'hybrid': 'outputs/p4/hybrid_ranking.csv'}
    missing = [f for f in files.values() if not (root / f).exists()]
    if missing:
        raise FileNotFoundError('Faltan resultados para el esquema de la app: ' + ', '.join(missing))
    out = {k: pd.read_csv(root / f, encoding='utf-8-sig') for k, f in files.items()}
    out['weights'] = out['weights'].set_index('id')['weight']
    out['contrib'] = out['contrib'].set_index('id')
    return out


def _card(bg, x, w, title, subtitle):
    bg.add_patch(FancyBboxPatch((x, .075), w, .79, boxstyle='round,pad=.0,rounding_size=.012', facecolor=CARD, edgecolor=LINE, linewidth=1.2))
    bg.text(x + .018, .835, title, fontsize=17, weight='bold', color=TEXT, va='center')
    bg.text(x + .018, .805, subtitle, fontsize=10, color=MUTED, va='center')


def _clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(LINE)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.set_facecolor('none')


def generate_app_mockup(root=ROOT):
    """Esquema de tres pantallas de la app con los resultados reales del equipo (sin cifras escritas a mano)."""
    root = Path(root)
    out = root / 'outputs' / 'p1'
    out.mkdir(parents=True, exist_ok=True)
    p1, _ = load_inputs(root / 'data')
    meta = json.loads((root / 'data' / 'metadata.json').read_text(encoding='utf-8-sig'))
    r = _read_results(root)
    ahp = r['ahp'].sort_values('rank')
    best = ahp.iloc[0]['id']
    top_two = r['contrib'].loc[best].sort_values(ascending=False).index[:2]
    wins = r['wins'].sort_values(['wins', 'id'], ascending=[False, True])
    hy = r['hybrid'].set_index('id')
    ids = list(p1.index)

    fig = plt.figure(figsize=(18, 8.6), facecolor=BG)
    bg = fig.add_axes([0, 0, 1, 1]); bg.set(xlim=(0, 1), ylim=(0, 1)); bg.axis('off')
    bg.text(.5, .955, 'EcoLavado | Diseño conceptual de la app', ha='center', fontsize=22, weight='bold', color=TEXT)
    bg.text(.5, .918, 'Recomendador de lavadoras: costo, desempeño y mitigación del cambio climático', ha='center', fontsize=11.5, color=MUTED)
    xs, w = (.02, .355, .69), .29
    _card(bg, xs[0], w, '1  Preferencias', 'El hogar fija restricciones y compara criterios')
    _card(bg, xs[1], w, '2  Resultados', 'Ranking y comparación de métodos')
    _card(bg, xs[2], w, '3  Estabilidad y precio', 'Qué tan firme es la recomendación')

    # Pantalla 1
    for i, (label, value) in enumerate([('Presupuesto máximo', f"${meta['budget_cop']:,.0f}".replace(',', '.') + ' COP'),
                                        ('Capacidad mínima', f"{meta['min_capacity_kg']:g} kg"),
                                        ('Ciclos de lavado por año', f"{meta['cycles_per_year']:g}")]):
        y = .745 - i * .058
        bg.add_patch(FancyBboxPatch((xs[0] + .018, y - .022), w - .036, .044, boxstyle='round,pad=.0,rounding_size=.008', facecolor='#e7f1ef', edgecolor='none'))
        bg.text(xs[0] + .03, y, label, fontsize=10.5, color=TEXT, va='center')
        bg.text(xs[0] + w - .03, y, value, fontsize=10.5, color=TEXT, weight='bold', va='center', ha='right')
    bg.text(xs[0] + .018, .572, 'Comparaciones pareadas (escala de Saaty 1 a 9)', fontsize=9.5, color=MUTED, va='center')
    bg.text(xs[0] + .018, .548, 'entre economía, desempeño y ambiente', fontsize=9.5, color=MUTED, va='center')
    ax = fig.add_axes([xs[0] + .07, .17, w - .095, .31]); _clean(ax)
    wt = r['weights'].reindex(list(NAMES))
    bars = ax.barh([f'{k} {NAMES[k]}' for k in wt.index][::-1], (wt * 100).to_numpy()[::-1], color=[ACCENT if k == 'Z6' else SOFT for k in wt.index][::-1])
    ax.bar_label(bars, fmt='%.1f%%', padding=3, fontsize=9, color=TEXT)
    ax.set_xlim(0, wt.max() * 100 * 1.25); ax.set_title('Peso resultante de cada criterio', loc='left', fontsize=10.5, color=TEXT)
    bg.add_patch(FancyBboxPatch((xs[0] + .05, .095), w - .1, .045, boxstyle='round,pad=.0,rounding_size=.01', facecolor=ACCENT, edgecolor='none'))
    bg.text(xs[0] + w / 2, .1175, 'Evaluar alternativas', ha='center', va='center', fontsize=11.5, color='white', weight='bold')

    # Pantalla 2
    ax = fig.add_axes([xs[1] + .07, .565, w - .095, .19]); _clean(ax)
    a = ahp.iloc[::-1]
    bars = ax.barh(a['id'], a['score'], color=[GOOD if i == best else SOFT for i in a['id']])
    ax.bar_label(bars, fmt='%.3f', padding=3, fontsize=9, color=TEXT)
    ax.set_xlim(0, a['score'].max() * 1.2); ax.set_title('Ranking AHP (mayor puntaje es mejor)', loc='left', fontsize=10.5, color=TEXT)
    cmp_ = r['comp'].set_index('id').loc[ahp['id']]
    cells = [[i, f'{int(c.rank_AHP)}', f'{int(c.rank_L1)}', f'{int(c.rank_L2)}', f'{int(c.rank_Linf)}'] for i, c in cmp_.iterrows()]
    tab = fig.add_axes([xs[1] + .018, .235, w - .036, .2]); tab.axis('off')
    t = tab.table(cellText=cells, colLabels=['Alternativa', 'AHP', 'L1', 'L2', 'L∞'], loc='center', cellLoc='center')
    t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.35)
    for (row, col), cell in t.get_celld().items():
        cell.set_edgecolor(LINE)
        if row == 0:
            cell.set_facecolor('#e2efef'); cell.set_text_props(weight='bold', color=TEXT)
        elif cells[row - 1][0] == best:
            cell.set_facecolor('#dcefec')
    tab.set_title('Posición por método (1 = mejor)', loc='left', fontsize=10.5, color=TEXT)
    em = p1['Z6']
    bg.text(xs[1] + .018, .215, f"Emisiones operacionales: {best} = {em[best]:.2f} kg CO₂e/año", fontsize=10, color=TEXT, va='center')
    bg.text(xs[1] + .018, .187, f"Mayor emisión: {em.idxmax()} = {em.max():.2f} kg CO₂e/año", fontsize=10, color=TEXT, va='center')
    bg.add_patch(FancyBboxPatch((xs[1] + .018, .095), w - .036, .075, boxstyle='round,pad=.0,rounding_size=.01', facecolor='#e7f1ef', edgecolor='none'))
    bg.text(xs[1] + .03, .1325, f"Recomendación: {best}. Aporta más en {NAMES[top_two[0]]} y {NAMES[top_two[1]]}.", fontsize=10, color=TEXT, va='center', weight='bold')

    # Pantalla 3
    ax = fig.add_axes([xs[2] + .07, .535, w - .095, .22]); _clean(ax)
    wi = wins.set_index('id').reindex(ids)
    bars = ax.bar(ids, wi['win_frequency'] * 100, color=[GOOD if i == wins.iloc[0]['id'] else SOFT for i in ids])
    ax.bar_label(bars, labels=[f"{int(n)}/20" for n in wi['wins']], padding=2, fontsize=9, color=TEXT)
    ax.set_ylim(0, 115); ax.set_ylabel('% de victorias', fontsize=9, color=TEXT)
    ax.set_title('Victorias en 20 escenarios de pesos aleatorios', loc='left', fontsize=10.5, color=TEXT)
    ax = fig.add_axes([xs[2] + .07, .24, w - .095, .21]); _clean(ax)
    x = range(len(ids)); bw = .38
    ax.bar([i - bw / 2 for i in x], hy.loc[ids, 'base_price_cop'] / 1e6, bw, color=SOFT, label='Precio base')
    ax.bar([i + bw / 2 for i in x], hy.loc[ids, 'predicted_price_cop'] / 1e6, bw, color=WARM, label='Precio predicho')
    ax.set_xticks(list(x), ids); ax.set_ylabel('Millones COP', fontsize=9, color=TEXT)
    ax.axhline(meta['budget_cop'] / 1e6, color=TEXT, linestyle='--', linewidth=1); ax.text(len(ids) - .5, meta['budget_cop'] / 1e6 + .04, 'presupuesto', ha='right', fontsize=8.5, color=TEXT)
    ax.set_ylim(0, meta['budget_cop'] / 1e6 * 1.18); ax.legend(frameon=False, fontsize=8.5, loc='lower center', ncol=2, bbox_to_anchor=(.5, -.32))
    ax.set_title('Precio base frente a precio predicho (regresión)', loc='left', fontsize=10.5, color=TEXT)
    order = ' > '.join(hy.sort_values('hybrid_rank').index)
    same = bool((hy['rank_change'] == 0).all())
    bg.text(xs[2] + .018, .155, f"Ranking híbrido: {order}", fontsize=10, color=TEXT, va='center', weight='bold')
    bg.text(xs[2] + .018, .12, 'El orden no cambia con los precios predichos.' if same else 'El orden cambia con los precios predichos.', fontsize=10, color=TEXT, va='center')
    bg.text(xs[2] + .018, .092, 'Datos sintéticos: no es evidencia de pronóstico real.', fontsize=9, color=MUTED, va='center')

    bg.text(.5, .03, 'Wireframe estático · Datos sintéticos · Valores leídos de outputs/p2, p3 y p4 (generados por run_all.py)', ha='center', fontsize=10, color=MUTED)
    fig.savefig(out / 'app_mockup.png', dpi=150, facecolor=BG)
    plt.close(fig)
