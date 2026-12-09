from __future__ import annotations
"""Fig C 1A Objective."""
from pathlib import Path
import os
import numpy as np
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import FixedLocator, FormatStrFormatter, MaxNLocator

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


FIGSIZE=(4.15,3.15)
AXES_POSITION=[.18,.12,.74,.73]
ELEVATION=24
AZIMUTH=-120
PLOT_LIM=.060
SURFACE_RESOLUTION=75
SURFACE_ALPHA=1.0
MESH_COLOR='#A1A5A6'
MESH_WIDTH=.18
X_TICKS=np.arange(-.060,.0601,.030)
Y_TICKS=np.arange(-.060,.0601,.030)
Z_TICK_STEP=.040
Z_LABEL_PAD=-1
SURFACE_CMAP='viridis'


def main():
    apply_style()
    u,qb,xi,gamma,H,w,J0,g,sol=slice_optima()
    t=np.linspace(-PLOT_LIM,PLOT_LIM,SURFACE_RESOLUTION)
    C1,C2=np.meshgrid(t,t)

    # Actual distortion risk minimized in the manuscript.
    # J(q)=-<gamma,q> and J(q_c1,c2)=-J0-g[0]*c1-g[1]*c2.
    J=-J0-g[0]*C1-g[1]*C2
    fig=plt.figure(figsize=FIGSIZE)
    ax=fig.add_axes(AXES_POSITION,projection='3d',computed_zorder=False)
    ax.plot_surface(
        C1,C2,J,cmap=SURFACE_CMAP,
        alpha=SURFACE_ALPHA,edgecolor=MESH_COLOR,linewidth=MESH_WIDTH,
        antialiased=True,rstride=2,cstride=2,shade=False,zorder=1,
    )
    ax.scatter([0],[0],[-J0],color='black',s=33,
               edgecolor='white',linewidth=.35,depthshade=False,zorder=8)

    clean_3d(ax)
    ax.view_init(elev=ELEVATION,azim=AZIMUTH)
    ax.set_xlim(-PLOT_LIM,PLOT_LIM)
    ax.set_ylim(-PLOT_LIM,PLOT_LIM)
    z_lo=float(np.floor(J.min()/Z_TICK_STEP)*Z_TICK_STEP)
    z_hi=float(np.ceil(J.max()/Z_TICK_STEP)*Z_TICK_STEP)
    ax.set_zlim(z_lo,z_hi)
    ax.xaxis.set_major_locator(FixedLocator(X_TICKS))
    ax.yaxis.set_major_locator(FixedLocator(Y_TICKS))
    ax.zaxis.set_major_locator(FixedLocator(
        np.linspace(z_lo,z_hi,round((z_hi-z_lo)/Z_TICK_STEP)+1)
    ))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.zaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.set_box_aspect((1,1,.8))
    ax.set_xlabel(r'Perturbation $c_1$',labelpad=0)
    ax.set_ylabel(r'Perturbation $c_2$',labelpad=0)
    ax.set_zlabel('')
    fig.text(.235,.48,r'$\mathcal{R}(q)$',rotation=90,ha='center',va='center',fontsize=9)
    ax.xaxis.set_tick_params(labelsize=7,pad=1)
    ax.yaxis.set_tick_params(labelsize=7,pad=1)
    ax.zaxis.set_tick_params(labelsize=7,pad=0)
    ax.set_title('',
                 loc='left',pad=1)
    save(fig)

if __name__=='__main__':main()
