"""R01 finite-stock guillotine packing; run: python cuttingstock.py."""
import csv
import itertools
import json
from time import perf_counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from logging_geometry import segment_stem, through_saw

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/cuttingstock'


def patterns(items, length, width):
    """Enumerate nondominated slicing rectangles for every feasible count vector.

    Keeping only componentwise minimal bounding boxes is exact for guillotine
    compositions. Layout entries are (type, x, y, length, width), in inches.
    """
    limits = [int(length // l) * int(width // w) for l, w in items]
    states = {}
    counts = sorted(itertools.product(*(range(k + 1) for k in limits)), key=sum)
    for count in counts:
        if not any(count) or sum(n*l*w for n,(l,w) in zip(count,items)) > length*width+1e-7:
            continue
        candidates = []
        if sum(count) == 1:
            t = count.index(1)
            l,w = items[t]
            candidates = [(l,w,[(t,0.,0.,l,w)])]
        else:
            for a in itertools.product(*(range(n+1) for n in count)):
                b = tuple(n-v for n,v in zip(count,a))
                if a > b or a not in states or b not in states:
                    continue
                for al,aw,ap in states[a]:
                    for bl,bw,bp in states[b]:
                        for l,w,dx,dy in ((al+bl,max(aw,bw),al,0), (max(al,bl),aw+bw,0,aw)):
                            if l<=length+1e-8 and w<=width+1e-8:
                                candidates.append((l,w,ap+[(t,x+dx,y+dy,ll,ww) for t,x,y,ll,ww in bp]))
        frontier=[]
        for l,w,p in sorted(candidates,key=lambda r:(r[0],r[1])):
            if not any(ll<=l+1e-8 and ww<=w+1e-8 for ll,ww,_ in frontier):
                frontier.append((l,w,p))
        if frontier:
            states[count]=frontier
    return [(c, layouts[0][2]) for c,layouts in states.items()]


def validate(layout, stock, demand):
    actual = np.zeros(len(demand), dtype=int)
    for b, pieces in layout:
        length,width = stock[b]
        for i,(t,x,y,l,w) in enumerate(pieces):
            actual[t]+=1
            assert min(x,y)>=-1e-7 and x+l<=length+1e-7 and y+w<=width+1e-7
            for _,xx,yy,ll,ww in pieces[:i]:
                assert x+l<=xx+1e-7 or xx+ll<=x+1e-7 or y+w<=yy+1e-7 or yy+ww<=y+1e-7
    assert list(actual)==list(demand)
    assert len({b for b,_ in layout})==len(layout)


def unrestricted_pattern(items, count, length, width):
    """Continuous coordinates and four binary separation choices per pair."""
    pieces=[(t,l,w) for t,(l,w) in enumerate(items) for _ in range(count[t])]
    n=len(pieces); pairs=list(itertools.combinations(range(n),2)); size=2*n+4*len(pairs)
    lower=np.zeros(size); upper=np.ones(size); integrality=np.zeros(size)
    for i,(_,l,w) in enumerate(pieces):
        upper[2*i:2*i+2]=[length-l,width-w]
    integrality[2*n:]=1
    constraints=[]; bounds=[]
    for k,(i,j) in enumerate(pairs):
        z=2*n+4*k
        for a,b,dim,extent,M,d in ((i,j,0,pieces[i][1],length,0),(j,i,0,pieces[j][1],length,1),
                                  (i,j,1,pieces[i][2],width,2),(j,i,1,pieces[j][2],width,3)):
            constraints.append({2*a+dim:1,2*b+dim:-1,z+d:M});bounds.append(M-extent)
        constraints.append({z+d:-1 for d in range(4)});bounds.append(-1)
    # Identical pieces may be indexed in nondecreasing longitudinal position.
    for i in range(n-1):
        if pieces[i][0]==pieces[i+1][0]:
            constraints.append({2*i:1,2*(i+1):-1});bounds.append(0)
    matrix=lil_matrix((len(constraints),size))
    for row,terms in enumerate(constraints):
        for col,value in terms.items(): matrix[row,col]=value
    started=perf_counter()
    result=milp(np.zeros(size),integrality=integrality,bounds=Bounds(lower,upper),
                constraints=LinearConstraint(matrix.tocsr(),-np.inf,np.array(bounds)),options={'time_limit':0.5})
    elapsed=perf_counter()-started
    layout=None if result.x is None else [(t,float(result.x[2*i]),float(result.x[2*i+1]),l,w) for i,(t,l,w) in enumerate(pieces)]
    return layout,int(result.status),elapsed


def non_guillotine_patterns(items,length,width,base):
    known=dict(base); unresolved=[]; timings=[]; impossible=[]
    limits=[int(length//l)*int(width//w) for l,w in items]
    for count in sorted(itertools.product(*(range(k+1) for k in limits)),key=sum):
        if not any(count) or count in known or sum(c*l*w for c,(l,w) in zip(count,items))>length*width+1e-7:
            continue
        # Long intervals share a common longitudinal intersection.
        if sum(c*w for c,(l,w) in zip(count,items) if l>length/2)>width+1e-7: continue
        if any(all(a<=b for a,b in zip(bad,count)) for bad in impossible): continue
        layout,status,seconds=unrestricted_pattern(items,count,length,width)
        timings.append({'count':count,'status':status,'solve_seconds':seconds})
        if layout is not None: known[count]=layout
        elif status==2: impossible.append(count)
        else: unresolved.append(count)
    return list(known.items()),unresolved,timings


def main(version="guillotine", frame_id="R01"):
    out = OUT / f"{frame_id}-20ftAB" / version
    out.mkdir(parents=True,exist_ok=True)
    with (ROOT/'outputs/roof_20ft_pinned_uniform/roof_frame_boards.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['specimen']==frame_id]
    if not rows: raise ValueError(f'No sized members for {frame_id}')
    items=[]; quantities=[]
    for r in rows:
        assert abs(float(r['thickness_in'])-1.5)<1e-6
        item=(float(r['length_ft'])*12,float(r['depth_in']))
        if item not in items:
            items.append(item); quantities.append(0)
        quantities[items.index(item)]+=1
    stock=[(log['length_ft']*12,b['width_in']) for log in segment_stem(60)
           for b in through_saw(24)['boards']]
    area=sum(l*w for l,w in stock); frame=sum(q*l*w for q,(l,w) in zip(quantities,items))
    upper=int(area//frame)
    cache={}; columns=[]; pattern_checks=[]; unknown=[]
    groups={}
    for b,size in enumerate(stock): groups.setdefault(size,[]).append(b)
    for b,(l,w) in enumerate(stock):
        key=(l,w)
        if key not in cache:
            cache[key]=patterns(items,l,w)
            if version=="non_guillotine":
                cache[key],pending,checks=non_guillotine_patterns(items,l,w,cache[key])
                unknown.extend({"board_size":key,"count":c} for c in pending)
                pattern_checks.extend({"board_size":key,**c} for c in checks)
                print("Patterns",key,"unresolved",len(pending),flush=True)
        if b==groups[key][0]: columns.extend((b,c,p) for c,p in cache[key])
    matrix=lil_matrix((3+len(stock),len(columns)))
    for k,(b,c,_) in enumerate(columns):
        matrix[:3,k]=np.array(c)[:,None]; matrix[3+b,k]=1
    matrix=matrix.tocsr()
    capacities=np.zeros(len(stock))
    for members in groups.values(): capacities[members[0]]=len(members)
    column_limits=np.array([capacities[b] for b,_,_ in columns])
    results=[]
    for n in range(1,upper+1):
        demand=np.array(quantities)*n
        for objective in ('min_waste','min_master_items'):
            costs=np.array([stock[b][0]*stock[b][1]/144 if objective=='min_waste' else 1 for b,_,_ in columns])
            started=perf_counter()
            res=milp(costs,integrality=np.ones(len(columns)),bounds=Bounds(0,column_limits),
                     constraints=LinearConstraint(matrix,np.r_[demand,np.zeros(len(stock))],np.r_[demand,capacities]),
                     options={'time_limit':60,'mip_rel_gap':0})
            record={'pattern_pool_complete':not unknown,'solve_seconds':perf_counter()-started,'frames':n,'objective':objective,'status':int(res.status),'message':res.message,'layout':[]}
            if res.x is not None:
                layout=[]; assigned={key:0 for key in groups}
                for k,(b,c,p) in enumerate(columns):
                    key=stock[b]
                    for _ in range(int(round(res.x[k]))):
                        physical=groups[key][assigned[key]]; assigned[key]+=1
                        layout.append((physical,p))
                validate(layout,stock,demand)
                used=sum(stock[b][0]*stock[b][1] for b,_ in layout)
                record.update(layout=layout,boards_used=len(layout),unused_opened_ft2=(used-n*frame)/144,
                              mip_gap=float(res.mip_gap),dual_bound=float(res.mip_dual_bound))
            results.append(record)
            print(n,objective,record['status'],record.get('boards_used'),f"{record['solve_seconds']:.3f}s",flush=True)
    payload={'assumptions':'24 inch cylinder, 60 ft stem; 3 x 16 ft + 12 ft logs; 1.5 inch thickness; zero kerf and trim; no rotation',
             'frame_id':frame_id,'version':version,'pattern_pool_complete':not unknown,'unresolved_patterns':unknown,'pattern_feasibility_checks':pattern_checks,'stock_in':stock,'items_in':items,'per_frame_quantities':quantities,'stock_area_ft2':area/144,
             'frame_area_ft2':frame/144,'area_upper_bound':upper,'results':results}
    (out/'solutions.json').write_text(json.dumps(payload,indent=2))
    with (out/'summary.csv').open('w') as f:
        fields=['frames','objective','status','boards_used','unused_opened_ft2','mip_gap','dual_bound','solve_seconds','pattern_pool_complete']
        writer=csv.DictWriter(f,fields,extrasaction='ignore');writer.writeheader();writer.writerows(results)
    render(payload,out)


def draw_overview(fig, slot, payload):
    """Input geometry and stock inventory, separate from any selected solution."""
    from matplotlib.patches import Circle, Ellipse
    panels=slot.subgridspec(2,3,hspace=.5,wspace=.28)
    colors=['#e6a35c','#8d9ed9','#75bba6']
    data=json.loads((ROOT/'outputs/roof_20ft_pinned_uniform/roof_frame_analysis.json').read_text())
    frame=next(s['frame'] for s in data['specimens'] if s['id']==payload.get('frame_id','R01'))
    ax=fig.add_subplot(panels[0,0])
    roles={'top_chord':0,'bottom_chord':1,'web':2}
    for member in frame['members']:
        a,b=np.array(frame['nodes'][member['start']]),np.array(frame['nodes'][member['end']])
        ax.plot([a[0],b[0]],[a[1],b[1]],color=colors[roles[member['role']]],lw=7,solid_capstyle='butt')
    nodes=np.array(frame['nodes']);ax.scatter(nodes[:,0],nodes[:,1],s=25,facecolor='white',edgecolor='#444',zorder=3)
    ax.text(10,-1.4,'20 ft span · 5 ft rise',ha='center',fontsize=12)
    ax.set(xlim=(-1,21),ylim=(-2,7),aspect='equal');ax.axis('off')
    ax.set_title(f"{payload.get('frame_id','R01')} {frame['function'].replace('_',' ')}",fontsize=15,fontweight='bold')

    ax=fig.add_subplot(panels[0,1]);y=0
    for t,((length,width),q) in enumerate(zip(payload['items_in'],payload['per_frame_quantities'])):
        ax.text(0,y-5,f'{q} × {length/12:.2f} ft × {width:.2f} in',fontsize=11)
        for _ in range(q):
            ax.add_patch(Rectangle((0,y),length,width,facecolor=colors[t],edgecolor='white'))
            y+=width+3
        y+=16
    ax.set(xlim=(-2,145),ylim=(y,-16),aspect='equal');ax.axis('off')
    ax.set_title('Required elements / one frame',fontsize=15,fontweight='bold')
    ax.text(0,y,f"{sum(payload['per_frame_quantities'])} pieces · 1.5 in thickness",fontsize=11)

    ax=fig.add_subplot(panels[0,2])
    start=0
    for length in (16,16,16,12):
        ax.add_patch(Rectangle((start,0),length-1,5,facecolor='#eee3d5',edgecolor='#997650'))
        ax.add_patch(Ellipse((start+length-1,2.5),1.5,5,facecolor='#f5ecdf',edgecolor='#997650'))
        ax.text(start+(length-1)/2,-2,f'{length} ft',ha='center',fontsize=11)
        start+=length
    ax.text(30,9,'American beech · 24 in diameter',ha='center',fontsize=12)
    ax.text(30,-6,'60 ft cylindrical stem → four logs\nSchematic: diameter exaggerated',ha='center',fontsize=11)
    ax.set(xlim=(-2,63),ylim=(-10,14));ax.axis('off')
    ax.set_title('Stem and log lengths',fontsize=15,fontweight='bold')

    ax=fig.add_subplot(panels[1,0]);milling=through_saw(24)
    ax.add_patch(Circle((0,0),12,facecolor='#faf7f1',edgecolor='#997650'))
    for b in milling['boards']:
        ax.add_patch(Rectangle((-b['width_in']/2,b['lower_y_in']),b['width_in'],b['thickness_in'],facecolor='#ead7be',edgecolor='#997650',linewidth=.6))
    ax.set(xlim=(-14,14),ylim=(-15,14),aspect='equal');ax.axis('off')
    ax.set_title('Milling cross-section',fontsize=15,fontweight='bold')
    ax.text(0,-14,'15 boards / log · 1.5 in thick\nZero kerf / trim',ha='center',va='top',fontsize=11)

    ax=fig.add_subplot(panels[1,1:])
    stock=payload['stock_in']
    for b,(length,width) in enumerate(stock):
        log=b//15; index=b%15
        ax.add_patch(Rectangle((log*215,index*27),length,width,facecolor='#eee3d5',edgecolor='#999',linewidth=.6))
    for log in range(4):
        ax.text(log*215+96,-20,f'Log {log+1} · {stock[log*15][0]/12:g} ft',ha='center',fontsize=11)
    ax.set(xlim=(-5,860),ylim=(420,-40),aspect='equal');ax.axis('off')
    ax.set_title(f'Milled inventory · {len(stock)} boards · {payload["stock_area_ft2"]:.2f} ft²',fontsize=15,fontweight='bold',pad=18)


def render(payload,out):
    """Render saved incumbents; display wording does not alter solver statuses."""
    stock=payload['stock_in']; results=payload['results']
    counts=sorted({r['frames'] for r in results})
    by_key={(r['frames'],r['objective']):r for r in results}
    feasible={n:any(r['layout'] for r in results if r['frames']==n) for n in counts}
    heights=[7.5]
    for n in counts:
        heights.extend([.35,.85,4.4 if feasible[n] else .28])
    fig=plt.figure(figsize=(20,sum(heights)+2))
    grid=fig.add_gridspec(len(heights),2,height_ratios=heights,
                          left=.035,right=.985,bottom=.003,top=1-1.8/(sum(heights)+2),
                          hspace=.12,wspace=.08)
    draw_overview(fig,grid[0,:],payload)
    colors=['#e6a35c','#8d9ed9','#75bba6']
    for row,n in enumerate(counts):
        header=fig.add_subplot(grid[1+row*3,:]);header.axis('off')
        header.text(.5,.5,f'Number of frames: {n}',ha='center',va='center',fontsize=18,fontweight='bold')
        for col,objective in enumerate(('min_waste','min_master_items')):
            r=by_key[n,objective]
            title=fig.add_subplot(grid[1+row*3+1,col]);title.axis('off')
            title.text(.5,.86,objective.replace('_',' '),ha='center',va='top',fontsize=15,fontweight='bold')
            status={0:'solved',1:'time limit',2:'infeasible'}.get(r['status'],'solver error')
            if payload['unresolved_patterns']: status+=' (known patterns only)'
            detail=(f"{r['boards_used']} boards / {len(stock)} total boards · {r['unused_opened_ft2']:.2f} ft² unused in opened boards"
                    if r['layout'] else 'No feasible layout returned')
            title.text(.5,.43,f"{detail}\n{status} · solve {r['solve_seconds']:.3f} s",ha='center',va='top',fontsize=12)
            ax=fig.add_subplot(grid[1+row*3+2,col]);ax.axis('off')
            if not r['layout']: continue
            used={b for b,_ in r['layout']}
            intact=[b for b in range(len(stock)) if b not in used]
            # Row-major grids keep every board at the same scale within a cell.
            pitch_x=210; pitch_y=31; columns=6
            for index,(b,pieces) in enumerate(r['layout']):
                x0=(index%columns)*pitch_x; y0=(index//columns)*pitch_y
                l,w=stock[b]
                ax.add_patch(Rectangle((x0,y0),l,w,facecolor='#f4f4f4',edgecolor='#444',linewidth=.7))
                for t,x,y,ll,ww in pieces:
                    ax.add_patch(Rectangle((x0+x,y0+y),ll,ww,facecolor=colors[t],edgecolor='white',linewidth=.4))
            intact_start=((len(used)+columns-1)//columns)*pitch_y+32
            ax.text(0,intact_start-12,f'Remaining intact boards: {len(intact)}',fontsize=11,color='#666')
            for index,b in enumerate(intact):
                x0=(index%columns)*pitch_x; y0=intact_start+(index//columns)*pitch_y
                l,w=stock[b]
                ax.add_patch(Rectangle((x0,y0),l,w,facecolor='none',edgecolor='#999',linewidth=.8))
            if not intact: ax.text(0,intact_start+10,'None',fontsize=11,color='#666')
            bottom=intact_start+max(1,(len(intact)+columns-1)//columns)*pitch_y
            ax.set_xlim(-3,columns*pitch_x);ax.set_ylim(bottom+5,-5);ax.set_aspect('equal')
    fig.suptitle(f"{payload.get('frame_id','R01')} / 24-inch × 60-ft cylinder · {payload['version'].replace('_',' ')}\n"
                 f"Stock {payload['stock_area_ft2']:.2f} ft² · frame {payload['frame_area_ft2']:.2f} ft² · zero kerf / trim\n"
                 'Orange / blue / green: element size types · gray outlines: intact stock',
                 fontsize=18,y=1-.2/(sum(heights)+2))
    fig.savefig(out/'comparison.png',dpi=150)
    fig.savefig(out/'comparison.pdf')
    plt.close(fig)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--version',choices=['guillotine','non_guillotine','both'],default='both')
    parser.add_argument('--frame',choices=['R01','R02'],default='R01')
    args=parser.parse_args()
    for version in (['guillotine','non_guillotine'] if args.version=='both' else [args.version]):
        main(version,args.frame)
