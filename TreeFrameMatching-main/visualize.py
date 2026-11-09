"""Render a saved cutting plan from explicit analysis, tree, and solution JSON files."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def draw_overview(fig, slot, payload):
    """Input geometry and stock inventory, separate from any selected solution."""
    from matplotlib.patches import Circle, Ellipse
    rows=slot.subgridspec(2,1,hspace=.5)
    frame_panels=rows[0].subgridspec(1,2,wspace=.28)
    stock_panels=rows[1].subgridspec(1,3,width_ratios=[1,1,2],wspace=.28)
    colors=['#e6a35c','#8d9ed9','#75bba6']
    frame=payload['analyzed_frame']['specimen']['frame']
    tree=payload['milled_tree']
    logs=tree['logging']['logs']
    diameter=tree['logging']['diameter_in']
    parameters=frame['parameters']
    ax=fig.add_subplot(frame_panels[0])
    roles={'top_chord':0,'bottom_chord':1,'web':2}
    for member in frame['members']:
        a,b=np.array(frame['nodes'][member['start']]),np.array(frame['nodes'][member['end']])
        ax.plot([a[0],b[0]],[a[1],b[1]],color=colors[roles[member['role']]],lw=7,solid_capstyle='butt')
    nodes=np.array(frame['nodes']);ax.scatter(nodes[:,0],nodes[:,1],s=25,facecolor='white',edgecolor='#444',zorder=3)
    span=parameters['span_ft']; rise=parameters['peak_height_ft']
    ax.text(span/2,-rise*.28,f'{span:g} ft span · {rise:g} ft rise',ha='center',fontsize=12)
    ax.set(xlim=(-span*.05,span*1.05),ylim=(-rise*.4,rise*1.4),aspect='equal');ax.axis('off')
    ax.set_title(f"{payload.get('frame_id','R01')} {frame['function'].replace('_',' ')}",fontsize=15,fontweight='bold')

    ax=fig.add_subplot(frame_panels[1]);y=0
    item_colors = colors + list(plt.get_cmap('tab20').colors)
    for t,((length,width),q) in enumerate(zip(payload['items_in'],payload['per_frame_quantities'])):
        ax.text(0,y-5,f'{q} × {length/12:.2f} ft × {width:.2f} in',fontsize=11)
        for _ in range(q):
            ax.add_patch(Rectangle((0,y),length,width,facecolor=item_colors[t % len(item_colors)],edgecolor='white'))
            y+=width+3
        y+=16
    ax.set(xlim=(-2,max(l for l,w in payload['items_in'])+5),
           ylim=(y+12,-16),aspect='auto');ax.axis('off')
    ax.set_title('Required elements / one frame',fontsize=15,fontweight='bold')
    ax.text(0,y,f"{sum(payload['per_frame_quantities'])} pieces · {len(payload['items_in'])} unique shapes · {tree['boards'][0]['thickness_in']:g} in thickness",fontsize=11)

    ax=fig.add_subplot(stock_panels[0])
    start=0
    for log in logs:
        length=log['length_ft']
        ax.add_patch(Rectangle((start,0),length-1,5,facecolor='#eee3d5',edgecolor='#997650'))
        ax.add_patch(Ellipse((start+length-1,2.5),1.5,5,facecolor='#f5ecdf',edgecolor='#997650'))
        ax.text(start+(length-1)/2,-2,f'{length} ft',ha='center',fontsize=11)
        start+=length
    stem=tree['logging']['stem_length_ft']
    ax.text(stem/2,9,f"{tree['tree']['species']} · {diameter:g} in diameter",ha='center',fontsize=12)
    ax.text(stem/2,-6,f'{stem:g} ft cylindrical stem → {len(logs)} logs\nSchematic: diameter exaggerated',ha='center',fontsize=11)
    ax.set(xlim=(-2,stem+3),ylim=(-10,14));ax.axis('off')
    ax.set_title('Stem and log lengths',fontsize=15,fontweight='bold')

    ax=fig.add_subplot(stock_panels[1]);milling=tree['milling']; radius=diameter/2
    ax.add_patch(Circle((0,0),radius,facecolor='#faf7f1',edgecolor='#997650'))
    for b in milling['boards']:
        ax.add_patch(Rectangle((-b['width_in']/2,b['lower_y_in']),b['width_in'],b['thickness_in'],facecolor='#ead7be',edgecolor='#997650',linewidth=.6))
    ax.set(xlim=(-radius-2,radius+2),ylim=(-radius-3,radius+2),aspect='equal');ax.axis('off')
    ax.set_title('Milling cross-section',fontsize=15,fontweight='bold')
    ax.text(0,-radius-2,f"{len(milling['boards'])} boards / section · {milling['thickness_in']:g} in thick\nZero kerf / trim",ha='center',va='top',fontsize=11)

    ax=fig.add_subplot(stock_panels[2])
    stock=payload['stock_in']
    pitch_x=max(l for l,w in stock)+23
    pitch_y=max(w for l,w in stock)+3
    max_count=0
    for column,log in enumerate(logs):
        boards=[b for b in tree['boards'] if b['log_id']==log['id']]
        max_count=max(max_count,len(boards))
        for row,board in enumerate(boards):
            ax.add_patch(Rectangle((column*pitch_x,row*pitch_y),board['length_in'],board['width_in'],facecolor='#eee3d5',edgecolor='#999',linewidth=.6))
        ax.text(column*pitch_x+pitch_x/2,-20,f"Log {log['id']} · {log['length_ft']:g} ft",ha='center',fontsize=11)
    ax.set(xlim=(-5,len(logs)*pitch_x),ylim=(max_count*pitch_y+15,-40),aspect='equal');ax.axis('off')
    ax.set_title(f'Milled inventory · {len(stock)} boards · {payload["stock_area_ft2"]:.2f} ft²',fontsize=15,fontweight='bold',pad=18)


def draw_solution(ax, result, stock):
    """Draw one selected plan in either column-generation mode."""
    colors=['#e6a35c','#8d9ed9','#75bba6'] + list(plt.get_cmap('tab20').colors)
    r = result
    used={b for b,_ in r['layout']}
    intact=sorted((b for b in range(len(stock)) if b not in used),
                  key=lambda b: (-stock[b][0], -stock[b][1], b))
    # Row-major grids keep every board at the same scale within a cell.
    pitch_x=max(l for l,w in stock)+18; pitch_y=max(w for l,w in stock)+7; columns=6
    for index,(b,pieces) in enumerate(r['layout']):
        x0=(index%columns)*pitch_x; y0=(index//columns)*pitch_y
        l,w=stock[b]
        ax.add_patch(Rectangle((x0,y0),l,w,facecolor='#f4f4f4',edgecolor='#444',linewidth=.7))
        for t,x,y,ll,ww in pieces:
            ax.add_patch(Rectangle((x0+x,y0+y),ll,ww,facecolor=colors[t % len(colors)],edgecolor='white',linewidth=.4))
    intact_start=((len(used)+columns-1)//columns)*pitch_y+32
    ax.text(0,intact_start-12,f'Remaining intact boards: {len(intact)}',fontsize=11,color='#666')
    for index,b in enumerate(intact):
        x0=(index%columns)*pitch_x; y0=intact_start+(index//columns)*pitch_y
        l,w=stock[b]
        ax.add_patch(Rectangle((x0,y0),l,w,facecolor='none',edgecolor='#999',linewidth=.8))
    if not intact: ax.text(0,intact_start+10,'None',fontsize=11,color='#666')
    bottom=intact_start+max(1,(len(intact)+columns-1)//columns)*pitch_y
    ax.set_xlim(-3,columns*pitch_x);ax.set_ylim(bottom+5,-5);ax.set_aspect('equal')


def render_maximum(payload, out):
    """Show input geometry, only the maximum-frame plan, and full wall time."""
    result = payload['results'][0]
    stock = payload['stock_in']
    fig = plt.figure(figsize=(20, 17))
    grid = fig.add_gridspec(3, 1, height_ratios=[7.5, 2.3, 4.4],
                            left=.035, right=.985, bottom=.035, top=.90, hspace=.18)
    draw_overview(fig, grid[0], payload)
    title = fig.add_subplot(grid[1]); title.axis('off')
    label = 'Maximum frames' if result['maximum_certified'] else 'Best feasible frames (maximum unproven)'
    heading = f"{label}: {result['frames']}" if result['has_incumbent'] else 'No integer plan returned'
    title.text(.5, .98, heading, ha='center', va='top', fontsize=22, fontweight='bold')
    title.text(.5, .73, f"TOTAL OPTIMIZATION WALL TIME: {payload['optimization_wall_seconds']:.3f} s",
               ha='center', va='top', fontsize=19, fontweight='bold', color='#174f3b',
               bbox=dict(facecolor='#e5f3eb', edgecolor='#75bba6', boxstyle='round,pad=.45'))
    title.text(.5, .50,
               f"LP solves {result.get('lp_solve_seconds', 0):.3f} s · pricing {result.get('pricing_seconds', 0):.3f} s · "
               f"integer master {result.get('integer_solve_seconds', 0):.3f} s · {result['generated_columns']} generated patterns\n"
               f"Average fixed-frame MILP: {result['average_integer_solve_seconds']:.3f} s "
               f"across {result['integer_solve_count']} solves (excludes LP / pricing)\n"
               'Total includes input loading, setup and layout validation; excludes saving and plotting.',
               ha='center', va='top', fontsize=12)
    detail = (f"{result['boards_used']} / {len(stock)} boards opened · {result['intact_boards']} intact · "
              f"{result['unused_opened_ft2']:.2f} ft² unused in opened boards"
              if result['has_incumbent'] else result['message'])
    title.text(.5, .12, detail+'\n'+
               f"Certified frame interval: [{result['frame_lower_bound']}, {result['frame_upper_bound']}] · "
               f"minimum boards: {'certified' if result['min_boards_certified'] else 'unresolved'} · "
               f"{len(result['search_history'])} binary-search checks",
               ha='center', va='top', fontsize=13)
    ax = fig.add_subplot(grid[2]); ax.axis('off')
    if result['has_incumbent']:
        draw_solution(ax, result, stock)
    fig.suptitle(f"{payload['frame_id']} / {payload['milled_tree']['logging']['diameter_in']:g}-inch × {payload['milled_tree']['logging']['stem_length_ft']:g}-ft cylinder · guillotine\n"
                 'Binary search: maximum frames, then minimum opened boards · column generation\n'
                 'Colors: element size types · gray outlines: intact stock',
                 fontsize=18, y=.985)
    fig.savefig(out/'maximum_frames_column.png', dpi=150)
    plt.close(fig)


def render(frame_path, tree_path, solution_path, out):
    """Plot saved results without running optimization or reading parent files."""
    frame = json.loads(Path(frame_path).read_text())
    tree = json.loads(Path(tree_path).read_text())
    payload = json.loads(Path(solution_path).read_text())
    stock = [[b['length_in'], b['width_in']] for b in tree['boards']]
    if payload['frame_id'] != frame['specimen']['id'] or payload['stock_in'] != stock:
        raise ValueError('Solution does not match the supplied frame ID / board inventory')
    payload.update(analyzed_frame=frame, milled_tree=tree)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    render_maximum(payload, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frame', type=Path, required=True)
    parser.add_argument('--tree', type=Path, required=True)
    parser.add_argument('--solution', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    render(args.frame, args.tree, args.solution, args.out)
