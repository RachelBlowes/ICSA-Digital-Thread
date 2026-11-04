"""Render the cutting-stock algorithm explainer; no optimization is run."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent
fig, ax = plt.subplots(figsize=(17, 15))
fig.patch.set_facecolor('#f8fafc')
ax.set(xlim=(0, 17), ylim=(0, 15)); ax.axis('off')

def text(x,y,s,size=12,color='#172b40',weight='normal',ha='left'):
    ax.text(x,y,s,fontsize=size,color=color,weight=weight,ha=ha,va='top',linespacing=1.4)
def box(x,y,w,h,title,body,color='#e8eff6'):
    ax.add_patch(FancyBboxPatch((x,y-h),w,h,boxstyle='round,pad=0.12',facecolor=color,edgecolor='#bdcbd8',lw=1))
    text(x+.18,y-.12,title,13,weight='bold')
    text(x+.18,y-.47,body,11)
def arrow(a,b,label=None,rad=0):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=14,lw=1.6,color='#526c83',connectionstyle=f'arc3,rad={rad}'))
    if label: text((a[0]+b[0])/2+.1,(a[1]+b[1])/2,label,10)
def loop(points,label,at):
    for a,b in zip(points,points[1:]): arrow(a,b)
    text(*at,label,10,color='#166c68')

text(.45,14.85,'Cutting stock: where the solve loops happen',23,weight='bold')
text(.45,14.35,'A pattern is one feasible cutting layout on one stock board. A column records its piece counts, stock use, and cost.',12)
box(.55,13.85,15.9,.8,'Shared master model','Choose pattern quantities x: minimize cost; meet piece demand; respect finite board inventory. LP: x ≥ 0 real. Integer solve: x ≥ 0 integer.','#edf0f4')
text(.6,12.75,'A  Enumerate first — current cuttingstock.py',17,weight='bold')
text(9,12.75,'B  Generate on demand — alternative',17,weight='bold')
box(.65,12.2,6.5,.9,'A1  For each distinct board size','Reuse cached patterns for identical boards. Geometry is fixed.')
box(.65,10.9,6.5,2.05,'A2  Enumeration loop: grow feasible patterns','Visit count vectors in increasing total piece count.\nFor each split a + b: combine stored layouts horizontally\nand vertically; reject oversized layouts. Keep only\nnondominated bounding rectangles for each count vector.\nStore one feasible layout per count vector for the master.')
arrow((3.9,11.18),(3.9,11.03))
loop([(7.3,9.15),(7.85,9.15),(7.85,10.55),(7.3,10.55)],'next count\n/ split', (7.45,10.1))
box(.65,8.4,6.5,1.25,'A3  Optional non-guillotine completion','Loop over remaining candidate count vectors.\nRun a geometric feasibility MILP for each (0.5 s limit).\nAdd feasible layouts; retain unresolved checks as unknown.')
arrow((3.9,8.72),(3.9,8.53))
ax.text(.03,9.7,'next board size',rotation=90,fontsize=10,color='#166c68',ha='center',va='center')
box(.65,6.7,6.5,1.15,'A4  All known columns → integer master','For each frame count n, and for each of two objectives:\nset exact demand = n × per-frame demand; call MILP.\nThe same precomputed pattern pool is reused.')
arrow((3.9,7.02),(3.9,6.83))
loop([(.48,7.5),(.18,7.5),(.18,11.8),(.48,11.8)],'',(.21,12.0))
box(.65,5.05,6.5,1.25,'A5  Integer-search loop (inside HiGHS)','Solve LP relaxations at search nodes; branch on fractional\nchoices, apply cuts and bounds, prune nodes, update best\ninteger solution. Stop at proof or the 60 s time limit.')
arrow((3.9,5.42),(3.9,5.18))
loop([(7.3,4.1),(8.15,4.1),(8.15,6.25),(7.3,6.25)],'next n /\nobjective',(7.4,5.2))
box(9,12.2,6.9,.9,'B1  Start with a small pattern pool','Build a feasible restricted LP, or use Phase I artificials.','#e6f3ef')
box(9,10.9,6.9,1.3,'B2  Solve the restricted master LP','Allow fractional pattern quantities. Obtain demand dual\nprices π and stock-capacity duals μ. These prices tell the\npattern search which combinations are valuable.','#e6f3ef')
arrow((12.45,11.18),(12.45,11.03))
box(9,9.15,6.9,1.5,'B3  Pricing loop: search each stock size','Find a feasible pattern with minimum reduced cost:\nr = pattern cost − π · piece counts − μ[stock size].\n1D: knapsack. This 2D problem: guillotine DP or packing\noptimization, respecting the same geometry rules.','#e6f3ef')
arrow((12.45,9.47),(12.45,9.28))
box(9,7.2,6.9,1.15,'B4  Any negative reduced-cost pattern?','YES: add improving column(s), then re-solve B2.\nNO, certified for every size: the full-pattern LP is optimal.\nA timed-out pricing search is not a certificate.','#e6f3ef')
arrow((12.45,7.52),(12.45,7.33))
loop([(16.05,6.8),(16.6,6.8),(16.6,10.35),(16.05,10.35)],'YES\nrepeat', (16.1,8.5))
box(9,5.55,6.9,1.75,'B5  Convert the LP bound into a cutting plan','Integer LP optimum? It is already an optimal integer plan.\nOtherwise: solve a MILP over generated columns (a heuristic\nfor the full integer problem), or use branch-and-price:\nat each search node, repeat B2–B4 with branch restrictions.\nA matching valid lower bound can also certify optimality.','#e6f3ef')
arrow((12.45,5.92),(12.45,5.68),'NO')
box(.65,3.35,15.25,.85,'Final check — both routes','Assign physical boards; verify demand, containment, non-overlap, and inventory. Report status, gap, and pattern completeness.','#edf0f4')
arrow((3.9,3.67),(3.9,3.48)); arrow((12.45,3.67),(12.45,3.48))
text(.65,2.15,'Three different meanings of “solve loop”',15,weight='bold')
text(.65,1.72,'1  Pattern loop: enumerate candidates once (A), or alternate LP → pricing → add columns (B).\n2  LP algorithm loop: simplex pivots or interior-point steps inside each LP solve; columns stay fixed during that solve.\n3  Integer-search loop: branch-and-bound / cuts; branch-and-price additionally regenerates columns within search nodes.',12)
text(.65,.55,'Current implementation: finite-stock 2D rectangles, no rotation, zero kerf/trim. Enumeration is exact for the guillotine model; unresolved unrestricted checks limit proof.',10)
fig.savefig(OUT/'solve_loops.png',dpi=160,bbox_inches='tight',facecolor=fig.get_facecolor())
fig.savefig(OUT/'solve_loops.svg',bbox_inches='tight',facecolor=fig.get_facecolor())
plt.close(fig)
