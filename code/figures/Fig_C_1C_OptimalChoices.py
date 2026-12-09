from __future__ import annotations
"""Fig C 1C OptimalChoices."""
from pathlib import Path
import os
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, MaxNLocator
from matplotlib.patches import ConnectionPatch

ROOT_DIR = Path(os.environ.get('REPLICATION_FIGURE_DIR', Path(__file__).resolve().parent))
PLOTS_DIR=ROOT_DIR/'plots'
DATA_DIR=ROOT_DIR/'data'
STEM=Path(__file__).stem
FIGSIZE=(4.0,2.8)
DISTANCE_NAMES=('W2','W3','weightedW2','adaptive')
COLORS={'W2':'#FF00FF','W3':'#FFA500','weightedW2':'#0000FF',
        'adaptive':'#FF0000','benchmark':'#000000','ink':'#172B3A',
        'gray':'#8A969E','light_gray':'#DEE4E8'}
LABELS={'W2':r'$W_2$','W3':r'$W_3$',
        'weightedW2':r'Weighted $W_2$',
        'adaptive':r'Adaptive $D_{\mathcal{W}}$'}
EPS=1.0/24.0


def apply_style():
    try:
        import scienceplots
        plt.style.use(['science','no-latex'])
    except ImportError:
        plt.style.use('default')
    plt.rcParams.update({
        'font.family':'serif', 'font.serif':['STIXGeneral','Times New Roman','DejaVu Serif'],
        'mathtext.fontset':'stix', 'font.size':9,
        'axes.labelsize':9,'axes.titlesize':9,'legend.fontsize':9,
        'xtick.labelsize':9,'ytick.labelsize':9,
        'axes.linewidth':0.8,'axes.edgecolor':'black','axes.labelcolor':'black',
        'xtick.color':'black','ytick.color':'black',
        'xtick.direction':'in','ytick.direction':'in',
        'xtick.major.width':0.8,'ytick.major.width':0.8,
        'xtick.major.size':3,'ytick.major.size':3,'axes.grid':False,
        'figure.facecolor':'white','axes.facecolor':'white',
        'savefig.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,
        'svg.fonttype':'none',
    })


def ticks(ax, xlim, ylim=None, xstep=.02, ystep=None):
    ax.set_xlim(*xlim)
    if ylim is not None:ax.set_ylim(*ylim)
    if xstep is not None:
        lo,hi=xlim
        ax.xaxis.set_major_locator(FixedLocator(np.arange(lo,hi+xstep*.4,xstep)))
    if ystep is not None:
        lo,hi=ylim
        ax.yaxis.set_major_locator(FixedLocator(np.arange(lo,hi+ystep*.4,ystep)))
    else:ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.minorticks_off()
    ax.tick_params(axis='both',which='major',top=True,right=True,direction='in')
    ax.grid(False)


def save(fig):
    PLOTS_DIR.mkdir(exist_ok=True)
    for ext in ('pdf',):
        kw={'bbox_inches':'tight','pad_inches':0.08}
        if ext=='jpg':kw.update(dpi=450,pil_kwargs={'quality':95,'subsampling':0})
        fig.savefig(PLOTS_DIR/(STEM+'.'+ext),format=ext,**kw)
    plt.close(fig)
    print('Saved',STEM)


def analytic_example(n=601):
    """Section 4 exact example, discretized at midpoint quadrature nodes.

    h1 is proportional to u; h2 is an L2-orthogonal smooth shape.
    This is an affine *slice*, not a new financial model. All portfolio
    restrictions are checked on its feasible contour.
    """
    u=(np.arange(n)+.5)/n
    qb=u.copy()
    xi=9./8.-u/4.
    gamma=2.*u
    h1=u/np.sqrt(np.mean(u*u))
    v=u*(1-u)
    h2=v-h1*np.mean(h1*v)
    h2/=np.sqrt(np.mean(h2*h2))
    H=np.column_stack([h1,h2])
    weights=1.+u
    assert np.allclose(H.T@H/n,np.eye(2),atol=1e-6)
    # Analytical benchmark cost is 23/48, below initial budget 7/12.
    assert abs(xi@qb/n-23./48.)<1e-5
    return u,qb,xi,gamma,H,weights


def distance(d, name, weights):
    """Exact finite-grid interpretation of all four metric formulas."""
    d=np.asarray(d)
    if name=='W2':return np.sqrt(np.mean(d*d,axis=-1))
    if name=='W3':return np.mean(np.abs(d)**3,axis=-1)**(1/3)
    if name=='weightedW2':return np.sqrt(np.mean(weights*d*d,axis=-1))
    if name=='adaptive':
        h=d*d
        n=h.shape[-1]
        if n%2:raise ValueError('Adaptive half-grid uses even N')
        upper=np.partition(h,n//2,axis=-1)[...,n//2:]
        return np.sqrt(.5*np.mean(h,axis=-1)+np.sum(upper,axis=-1)/n)
    raise KeyError(name)


def metric_boundary(H,weights,name,epsilon=EPS,ngrid=1601):
    theta=np.linspace(0,2*np.pi,ngrid,endpoint=False)
    directions=np.column_stack([np.cos(theta),np.sin(theta)])
    d=directions@H.T
    scale=epsilon/distance(d,name,weights)
    xy=scale[:,None]*directions
    return xy


def calibrated_radii(H, weights):
    """The manuscript's common stress profile: d0(u)=epsilon sqrt(3) u.

    On the midpoint grid H[:, 0] is the numerically L2-normalized version of
    sqrt(3)*u. Calibrate each radius to the SAME grid stress displacement.
    This gives eps, sqrt(3)/4^(1/3)*eps, sqrt(7/4)*eps, sqrt(11/8)*eps
    in the continuous limit. Hence (c1,c2)=(EPS,0) is on every boundary.
    """
    reference_perturbation = EPS * H[:, 0]
    return {
        name: float(distance(reference_perturbation[None, :], name, weights)[0])
        for name in DISTANCE_NAMES
    }


def slice_optima(n=600):
    u,qb,xi,gamma,H,w=analytic_example(n)
    grad=H.T@gamma/n
    J0=float(qb@gamma/n)
    budget=7./12.
    results={}
    radii=calibrated_radii(H,w)
    for name in DISTANCE_NAMES:
        C=metric_boundary(H,w,name,epsilon=radii[name],ngrid=2400)
        g=C@grad
        i=int(np.argmax(g))
        t0=float(np.arctan2(C[i,1],C[i,0]))
        def at_angle(t):
            v=np.array([np.cos(t),np.sin(t)])
            r=radii[name]/float(distance((H@v)[None,:],name,w)[0])
            return r*v
        opt=minimize_scalar(lambda t:-float(at_angle(t)@grad),
                            bounds=(t0-.01,t0+.01),method='bounded',
                            options={'xatol':1e-12})
        xy=at_angle(opt.x)
        q=qb+H@xy
        assert abs(float(distance((q-qb)[None,:],name,w)[0])-radii[name])<2e-8
        assert np.min(q)>=-1e-9 and np.min(np.diff(q))>-1e-8
        assert float(xi@q/n)<=budget+1e-9
        results[name]={'xy':xy,'gain':float(xy@grad),'J':-float(J0+xy@grad),
                       'boundary':C,'budget':float(xi@q/n),'radius':radii[name]}
    return (u,qb,xi,gamma,H,w,J0,grad,results)


def clean_3d(ax):
    for a in (ax.xaxis,ax.yaxis,ax.zaxis):
        a.pane.fill=False
        a.pane.set_edgecolor('#DEE4E8')
        a.set_major_locator(MaxNLocator(4))
    ax.minorticks_off()
    ax.tick_params(axis='both',which='major',colors='black',labelsize=8,pad=1)
    ax.grid(False)
    ax.view_init(elev=25,azim=-61)

FIGSIZE=(4.15, 3.15)
AXIS_LIMIT=.060
AXIS_STEP=.020
CONTOUR_LW=1.25
FILL_ALPHA=0.03
INSET_RECT=[.12,.62,.42,.30]
ZOOM_ARC_RAD=.05
ARROW_START_SHIFT=(0.0, 0.0001)
ARROW_END_AXES=(1.0, 0.2)
LEGEND_LOC='lower left'
LEGEND_BBOX_TO_ANCHOR=None
LEGEND_NCOL=3
LEGEND_FRAMEON=False
LEGEND_FONTSIZE=7.0
LEGEND_LABELSPACING=0.25
LEGEND_COLUMN_SPACING=0.8
LEGEND_HANDLELENGTH=1.6


def main():
    apply_style()
    u,qb,xi,gamma,H,w,J0,g,sol=slice_optima()
    fig,ax=plt.subplots(figsize=FIGSIZE)
    for name in DISTANCE_NAMES:
        xy=sol[name]['boundary']
        xb=np.r_[xy[:,0],xy[0,0]]
        yb=np.r_[xy[:,1],xy[0,1]]
        ax.fill(xb, yb, color=COLORS[name], alpha=FILL_ALPHA, lw=0, zorder=1)
        ax.plot(xb, yb, color=COLORS[name], lw=CONTOUR_LW, label='_nolegend_', zorder=4)
        optimum=sol[name]['xy']
        ax.scatter([optimum[0]],[optimum[1]],s=44,color=COLORS[name],
                   edgecolor='#172B3A',linewidth=.50,label=LABELS[name],zorder=9)
    ax.scatter([0],[0],s=28,c='black',label='Benchmark',zorder=10)
    ticks(ax,(-AXIS_LIMIT,AXIS_LIMIT),(-AXIS_LIMIT,AXIS_LIMIT),
          xstep=AXIS_STEP,ystep=AXIS_STEP)
    ax.set_aspect('equal',adjustable='box')
    ax.set_xlabel(r'Perturbation $c_1$')
    ax.set_ylabel(r'Perturbation $c_2$')
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.set_title('Optimal choices within the slice',loc='left')
    legend_kwargs=dict(loc=LEGEND_LOC, fontsize=LEGEND_FONTSIZE, frameon=LEGEND_FRAMEON,
                       ncol=LEGEND_NCOL, labelspacing=LEGEND_LABELSPACING,
                       columnspacing=LEGEND_COLUMN_SPACING, handlelength=LEGEND_HANDLELENGTH,
                       borderaxespad=.35)
    if LEGEND_BBOX_TO_ANCHOR is not None:
        legend_kwargs['bbox_to_anchor']=LEGEND_BBOX_TO_ANCHOR
    ax.legend(**legend_kwargs)

    coords=np.array([sol[k]['xy'] for k in DISTANCE_NAMES])
    margin_1=max(.002,(coords[:,0].max()-coords[:,0].min())*.55)
    margin_2=max(.002,(coords[:,1].max()-coords[:,1].min())*.55)
    inset=ax.inset_axes(INSET_RECT)
    for name in DISTANCE_NAMES:
        C=sol[name]['boundary']; opt=sol[name]['xy']
        inset.plot(C[:,0],C[:,1],color=COLORS[name],lw=.85,alpha=.75)
        inset.scatter([opt[0]],[opt[1]],s=24,color=COLORS[name],
                      edgecolor='#172B3A',lw=.25,zorder=5)
    x0=np.floor((coords[:,0].min()-margin_1)*1000)/1000
    x1=np.ceil((coords[:,0].max()+margin_1)*1000)/1000
    y0=np.floor((coords[:,1].min()-margin_2)*1000)/1000
    y1=np.ceil((coords[:,1].max()+margin_2)*1000)/1000
    inset.set_xlim(x0,x1)
    inset.set_ylim(y0,y1)
    inset.tick_params(labelsize=6.3,which='major',direction='in',top=True,right=True)
    inset.xaxis.set_major_locator(FixedLocator([x0,(x0+x1)/2,x1]))
    inset.yaxis.set_major_locator(FixedLocator([y0,(y0+y1)/2,y1]))
    inset.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    inset.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    inset.minorticks_off()
    inset.set_title('Magnified optima',fontsize=7,pad=2)

    focus=coords.mean(axis=0)
    arrow_start=(float(focus[0] + ARROW_START_SHIFT[0]), float(focus[1] + ARROW_START_SHIFT[1]))
    arrow=ConnectionPatch(
        xyA=arrow_start, coordsA='data', axesA=ax,
        xyB=ARROW_END_AXES, coordsB='axes fraction', axesB=inset,
        arrowstyle='-|>', mutation_scale=10,
        connectionstyle=f'arc3,rad={ZOOM_ARC_RAD}',
        color='#353935', lw=1.1, clip_on=False, zorder=7,
    )
    ax.add_artist(arrow)
    fig.tight_layout(pad=.7)
    DATA_DIR.mkdir(exist_ok=True)
    with open(DATA_DIR/(STEM+'.csv'),'w') as fh:
        fh.write('distance,c1,c2,distortion_reward_gain,objective_value,budget_cost,radius\n')
        for k in DISTANCE_NAMES:
            r=sol[k]
            fh.write(f"{k},{r['xy'][0]:.12g},{r['xy'][1]:.12g},{r['gain']:.12g},{r['J']:.12g},{r['budget']:.12g},{r['radius']:.12g}\n")
    save(fig)

if __name__=='__main__':main()
