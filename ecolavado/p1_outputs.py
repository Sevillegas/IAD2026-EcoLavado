"""Figuras reproducibles para P1; sin inventar rankings."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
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
    fig,axes=plt.subplots(1,3,figsize=(15,6),facecolor='#eff4f3'); fig.suptitle('EcoLavado | Diseño conceptual',fontsize=22,weight='bold',color='#16444b')
    panels=[('01  Preferencias',['Presupuesto máximo: $2.800.000','Capacidad mínima: 8 kg','Comparaciones pareadas (Saaty)','Economía vs. desempeño','Economía vs. ambiente','Desempeño vs. ambiente','Comparar subcriterios por grupo','[ Evaluar alternativas ]']),('02  Resultados',['5 alternativas factibles','Ranking AHP: pendiente P2','L1 / L2 / L∞: pendiente P3','Comparación de posiciones','Atributos y unidades: tabla P1','Emisiones operacionales ↓','A4: 14,56 kg CO₂e/año','Explicación de recomendación: pendiente']),('03  Predicción',['20 escenarios de pesos: pendiente P4','Frecuencia de victorias por alternativa','Precio base vs. precio predicho','TRM, demanda y descuentos','Nuevo ranking AHP: pendiente P4','Comparación con ranking base','Validar presupuesto y capacidad','Advertencia: simulación sintética'])]
    for ax,(title,items) in zip(axes,panels):
        ax.set(xlim=(0,1),ylim=(0,1)); ax.axis('off'); ax.add_patch(FancyBboxPatch((.025,.04),.95,.92,boxstyle='round,pad=.015',facecolor='white',edgecolor='#a4bcbd')); ax.text(.08,.89,title,fontsize=15,weight='bold',color='#16444b');
        for i,t in enumerate(items):
            y=.79-i*.09; ax.add_patch(FancyBboxPatch((.07,y-.045),.86,.063,boxstyle='round,pad=.008',facecolor='#e7f1ef',edgecolor='none')); ax.text(.09,y-.01,t,fontsize=8.8,va='center',color='#24464b')
    fig.text(.5,.015,'Wireframe estático · Datos sintéticos · Sin recomendación global hasta integrar P2–P4',ha='center',fontsize=10); fig.tight_layout(rect=(0,.04,1,.92)); fig.savefig(out/'app_mockup.png',dpi=180); plt.close(fig)
