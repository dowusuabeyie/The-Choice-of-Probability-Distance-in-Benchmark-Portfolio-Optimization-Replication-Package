from __future__ import annotations
"""Fig C 2C Penalty WeightedW2."""
from pathlib import Path
import os
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, MaxNLocator

ROOT_DIR = Path(os.environ.get('REPLICATION_FIGURE_DIR', Path(__file__).resolve().parent))
PLOTS_DIR=ROOT_DIR/'plots'
DATA_DIR=ROOT_DIR/'data'
STEM=Path(__file__).stem
FIGSIZE=(4.0,2.8)
DISTANCE_NAMES=('W2','W3','weightedW2','adaptive')
COLORS={'W2':'#FF00FF','W3':'#00FFFF','weightedW2':'#FFA500',
        'adaptive':'#0000FF','benchmark':'#000000','ink':'#172B3A',
        'gray':'#8A969E','light_gray':'#DEE4E8'}
LABELS={'W2':r'$W_2$','W3':r'$W_3$',
        'weightedW2':r'Weighted $W_2$',
        'adaptive':r'Adaptive $D_{\mathcal{W}}$'}
EPS=1.0/24.0


FIGSIZE=(4.3,3.35)
X_LIM=(-0.05,0.05)
Y_LIM=(-0.05,0.05)
Z_LIM_PAD=1.04
X_TICKS=[-0.05, -0.025, 0.00, 0.025, 0.05]
Y_TICKS=[-0.05, -0.025, 0.00, 0.025, 0.05]
Z_NBINS=5
AXIS_FORMAT='%.2f'
VIEW_ELEV=20
VIEW_AZIM=-135
BOX_ASPECT=(1.0,1.0,0.78)

GRID_POINTS=65
SURFACE_ALPHA=0.98
SURFACE_SHADE=True
SURFACE_MESH=False
SURFACE_EDGECOLOR='#FFFFFF'
SURFACE_LINEWIDTH=0.28
SURFACE_RSTRIDE=1
SURFACE_CSTRIDE=1
SURFACE_ANTIALIASED=True

CONTOUR_COLOR='#172B3A'
CONTOUR_LW=0.7
CONTOUR_LS='--'
CONTOUR_ZLEVEL=1.0

BENCHMARK_SIZE=22
BENCHMARK_COLOR='black'
BENCHMARK_EDGECOLOR='white'
BENCHMARK_EDGEWIDTH=0.35

ZLABEL_TEXT=r'Normalized penalty'
ZLABEL_X=0.09
ZLABEL_Y=0.51
ZLABEL_ROTATION=90
ZLABEL_FONTSIZE=9

TITLE_LOC='left'
TITLE_PAD=1
TITLE_FONTSIZE=9


def apply_style():
    try:
        import scienceplots
        plt.style.use(['science','no-latex'])
    except ImportError:
        plt.style.use('default')
    plt.rcParams.update({
        'font.family':'serif', 'font.serif':['STIXGeneral','Times New Roman','DejaVu Serif'],
        'mathtext.fontset':'stix', 'font.size':9,
        'axes.labelsize':9,'axes.titlesize':9,'legend.fontsize':8,
        'xtick.labelsize':8,'ytick.labelsize':8,
        'axes.linewidth':0.8,'axes.edgecolor':'black','axes.labelcolor':'black',
        'xtick.color':'black','ytick.color':'black',
        'xtick.direction':'in','ytick.direction':'in',
        'xtick.major.width':0.8,'ytick.major.width':0.8,
        'xtick.major.size':3,'ytick.major.size':3,'axes.grid':False,
        'figure.facecolor':'white','axes.facecolor':'white',
        'savefig.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,
        'svg.fonttype':'none',
    })


def save(fig):
    PLOTS_DIR.mkdir(exist_ok=True)
    for ext in ('pdf',):
        kw={'bbox_inches':'tight','pad_inches':0.08}
        if ext=='jpg':kw.update(dpi=450,pil_kwargs={'quality':95,'subsampling':0})
        fig.savefig(PLOTS_DIR/(STEM+'.'+ext),format=ext,**kw)
    plt.close(fig)
    print('Saved',STEM)


def analytic_example(n=601):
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
    assert abs(xi@qb/n-23./48.)<1e-5
    return u,qb,xi,gamma,H,weights


def distance(d, name, weights):
    d=np.asarray(d)
    if name=='W2':
        return np.sqrt(np.mean(d*d,axis=-1))
    if name=='W3':
        return np.mean(np.abs(d)**3,axis=-1)**(1/3)
    if name=='weightedW2':
        return np.sqrt(np.mean(weights*d*d,axis=-1))
    if name=='adaptive':
        h=d*d
        n=h.shape[-1]
        if n%2:
            raise ValueError('Adaptive half-grid uses even N')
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


def slice_optima(n=600):
    u,qb,xi,gamma,H,w=analytic_example(n)
    grad=H.T@gamma/n
    J0=float(qb@gamma/n)
    budget=7./12.
    results={}
    for name in DISTANCE_NAMES:
        C=metric_boundary(H,w,name,ngrid=2400)
        g=C@grad
        i=int(np.argmax(g))
        t0=float(np.arctan2(C[i,1],C[i,0]))
        def at_angle(t):
            v=np.array([np.cos(t),np.sin(t)])
            r=EPS/float(distance((H@v)[None,:],name,w)[0])
            return r*v
        opt=minimize_scalar(lambda t:-float(at_angle(t)@grad),
                            bounds=(t0-.01,t0+.01),method='bounded',
                            options={'xatol':1e-12})
        xy=at_angle(opt.x)
        q=qb+H@xy
        assert abs(float(distance((q-qb)[None,:],name,w)[0])-EPS)<2e-8
        assert np.min(q)>=-1e-9 and np.min(np.diff(q))>-1e-8
        assert float(xi@q/n)<=budget+1e-9
        results[name]={'xy':xy,'gain':float(xy@grad),'J':float(J0+xy@grad),
                       'boundary':C,'budget':float(xi@q/n)}
    return (u,qb,xi,gamma,H,w,J0,grad,results)


def clean_3d(ax):
    for a in (ax.xaxis,ax.yaxis,ax.zaxis):
        a.pane.fill=False
        a.pane.set_edgecolor('#DEE4E8')
        a.set_major_locator(MaxNLocator(Z_NBINS))
    ax.minorticks_off()
    ax.tick_params(axis='both',which='major',colors='black',labelsize=8,pad=1)
    ax.grid(False)
    ax.view_init(elev=VIEW_ELEV,azim=VIEW_AZIM)
    ax.xaxis.set_major_formatter(FormatStrFormatter(AXIS_FORMAT))
    ax.yaxis.set_major_formatter(FormatStrFormatter(AXIS_FORMAT))
    ax.zaxis.set_major_formatter(FormatStrFormatter(AXIS_FORMAT))

NAME='weightedW2'


def main():
    apply_style()
    u,qb,xi,gamma,H,w,J0,g,sol=slice_optima()
    p=3 if NAME=='W3' else 2
    lim=max(abs(X_LIM[0]), abs(X_LIM[1]), abs(Y_LIM[0]), abs(Y_LIM[1]))
    t=np.linspace(-lim,lim,GRID_POINTS)
    A,B=np.meshgrid(t,t)
    diffs=np.stack([A,B],axis=-1).reshape(-1,2)@H.T
    D=distance(diffs,NAME,w).reshape(A.shape)
    P=(D/EPS)**p

    fig=plt.figure(figsize=FIGSIZE)
    ax=fig.add_axes([.11,.08,.80,.80],projection='3d')
    surf = ax.plot_surface(
        A,B,P,
        color=COLORS[NAME],
        alpha=SURFACE_ALPHA,
        edgecolor=(SURFACE_EDGECOLOR if SURFACE_MESH else 'none'),
        linewidth=(SURFACE_LINEWIDTH if SURFACE_MESH else 0.0),
        antialiased=SURFACE_ANTIALIASED,
        rstride=SURFACE_RSTRIDE,
        cstride=SURFACE_CSTRIDE,
        shade=SURFACE_SHADE,
    )
    boundary=sol[NAME]['boundary']
    ax.plot(boundary[:,0],boundary[:,1],CONTOUR_ZLEVEL*np.ones(len(boundary)),
            color=CONTOUR_COLOR,lw=CONTOUR_LW,ls=CONTOUR_LS,zorder=8)
    ax.scatter([0],[0],[0],color=BENCHMARK_COLOR,s=BENCHMARK_SIZE,
               edgecolor=BENCHMARK_EDGECOLOR,linewidth=BENCHMARK_EDGEWIDTH,
               depthshade=False,zorder=10)

    clean_3d(ax)
    ax.set_xlim(*X_LIM); ax.set_ylim(*Y_LIM)
    ax.xaxis.set_major_locator(FixedLocator(X_TICKS))
    ax.yaxis.set_major_locator(FixedLocator(Y_TICKS))
    ax.set_zlim(0,6.0)
    ax.set_box_aspect(BOX_ASPECT)
    ax.set_xlabel(r'Perturbation $c_1$',labelpad=1)
    ax.set_ylabel(r'Perturbation $c_2$',labelpad=1)
    ax.set_zlabel('')
    fig.text(ZLABEL_X,ZLABEL_Y,ZLABEL_TEXT,rotation=ZLABEL_ROTATION,
             ha='center',va='center',fontsize=ZLABEL_FONTSIZE)
    title={
      'W2':r'$W_2$',
      'W3':r'$W_3$',
      'weightedW2':r'Weighted $W_2$',
      'adaptive':r'Adaptive $D_{\mathcal{W}}$',
    }[NAME]
    ax.set_title(title,loc=TITLE_LOC,y=0.9,pad=0,fontsize=TITLE_FONTSIZE)
    save(fig)

if __name__=='__main__':
    main()
