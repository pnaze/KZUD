"""Exact moment dynamics, with asymptotic reference curves for KZUD."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import airy, gamma, digamma
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from matplotlib.ticker import LogLocator, NullLocator

G=1e-3 # m=lambda0=kBT=1
OUT=Path(__file__).resolve().parent
def solve(tau,rtol=1e-6):
    a,b=G*tau,tau
    shifted=tau<2
    # For small processes evolve deviations from equilibrium to avoid
    # catastrophic cancellation in the very small heat.
    def fun(u,v):
        s=1-u
        x,y,z,w,q=v
        if shifted:
            return [2*b*y,b*(u+z-s*x)-a*s*y,-2*b*s*y-2*a*s*z,(1+x)/2,-a*s*z]
        return [2*b*y,b*(z-s*x)-a*s*y,-2*b*s*y-2*a*s*(z-1),x/2,a*s*(1-z)]
    def jac(u,v):
        s=1-u
        return [[0,2*b,0,0,0],[-b*s,-a*s,b,0,0],[0,-2*b*s,-2*a*s,0,0],[.5,0,0,0,0],[0,0,-a*s,0,0]]
    atol=1e-13 if shifted else np.array([1e-7,1e-7,1e-7,1e-9,1e-9])*(rtol/1e-6)
    sol=solve_ivp(fun,(0,1),[0.,0.,0.,0.,0.] if shifted else [1.,0.,1.,0.,0.],
                  method='Radau',jac=jac,rtol=rtol,atol=atol)
    if not sol.success: raise RuntimeError(sol.message)
    x,y,z,w,q=sol.y[:,-1]
    U=(1+z)/2 if shifted else z/2
    return tau,w,q,U,abs(1-w+q-U)

def main(reuse=False):
    t=np.geomspace(1e-3,1e8,177)
    if reuse:
        d=np.loadtxt(OUT/"KZUD_scalings.csv",delimiter=",",skiprows=1)
    else:
        with ProcessPoolExecutor(max_workers=4) as pool:
            d=np.array(list(pool.map(solve,t)))
    np.savetxt(OUT/'KZUD_scalings.csv',d,delimiter=',',header='tau,minus_W_over_kBT,Q_over_kBT,U_over_kBT,first_law_residual',comments='')
    check=np.array([solve(x,rtol=2e-7) for x in [1e-3,0.1,1,10,100,1e3,1e4,1e6,1e8]])
    base=np.array([solve(x) for x in check[:,0]])
    print('Max first-law residual:',np.max(d[:,4]))
    print('Max relative convergence difference:', np.max(abs(check[:,1:4]-base[:,1:4])/abs(check[:,1:4]),axis=0))
    print('Last row:',d[-1])
    t,w,q,u=d[:,:4].T
    ai,aip,bi,bip=airy(0)
    ch=np.pi/2*(aip*aip+bip*bip)
    C=ch*gamma(.75)/2**.25
    CW=(np.log(2)+digamma(.25))/4
    CQ=-1-CW
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.linewidth':.8,
        'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
        'axes.labelsize':11,'legend.fontsize':8.5,'pdf.fonttype':42})
    fig,axs=plt.subplots(3,1,figsize=(7.1,7.6),sharex=True,gridspec_kw={'hspace':.13})
    colors=['#1b619b','#b34c18','#147d70']
    for ax,y,c,label in zip(axs,[w,q,u],colors,[r'$-W/(k_BT)$',r'$Q/(k_BT)$',r'$U/(k_BT)$']):
        ax.loglog(t,y,color=c,lw=2.1,label='Numerical dynamics',zorder=3)
        ax.set_ylabel(label)
        ax.axvline(1,color='.55',ls=':',lw=.9)
        ax.axvline(1/G,color='.55',ls=':',lw=.9)
        ax.set_xlim(t[0],t[-1])
        ax.grid(which='major',color='.9',lw=.5)
        ax.xaxis.set_major_locator(LogLocator(base=10,numticks=12))
        ax.xaxis.set_minor_locator(NullLocator())
    def ref(ax,lo,hi,fn,label,ls='--'):
        x=np.geomspace(lo,hi,150)
        ax.loglog(x,fn(x),color='#252525',ls='--',lw=1.35,label=label,zorder=4)
    ref(axs[0],1e-3,.5,lambda t:.5+t*t/24,r'Sudden: $1/2+b^2/24$')
    ref(axs[0],8,250,lambda t:1-ch*t**(-1/3)+G*t/10,r'Intermediate: $1-c_Hb^{-1/3}+a/10$','-.')
    ref(axs[0],1e4,1e8,lambda t:.25*np.log(G*t)-CW,r'Slow: $\frac{1}{4}\ln a-\mathcal{C}_W$',(0,(6,2)))
    ref(axs[1],1e-3,.65,lambda t:G*t**3/120,r'Sudden: $\tau^3$')
    ref(axs[1],8,250,lambda t:G*t/10,r'Intermediate: $\tau$','-.')
    ref(axs[1],1e4,1e8,lambda t:.25*np.log(G*t)+CQ,r'Slow: $\frac{1}{4}\ln a+\mathcal{C}_Q$',(0,(6,2)))
    ref(axs[2],1e-3,.5,lambda t:.5-t*t/24,r'Sudden: $1/2-b^2/24$')
    ref(axs[2],7,300,lambda t:ch*t**(-1/3),r'Intermediate: $\tau^{-1/3}$','-.')
    ref(axs[2],1e4,1e8,lambda t:C*(G**3/t)**(1/12),r'Slow: $\tau^{-1/12}$',(0,(6,2)))
    axs[0].set_ylim(.42,5.0)
    axs[1].set_ylim(3e-15,10)
    axs[2].set_ylim(.012,.8)
    axs[0].set_yticks([.5,1,2,4],labels=['0.5','1','2','4'])
    axs[2].set_yticks([.02,.05,.1,.2,.5],labels=['0.02','0.05','0.1','0.2','0.5'])
    # Label the tau-dependences directly near the corresponding curves.
    # A, B, C in panel (a) are positive amplitudes; A is shared with (c).
    labels=[
        (0,.015,.62,r'$1/2+A\tau^2$'),
        (0,30,1.23,r'$1-B\tau^{-1/3}+C\tau$'),
        (0,2e5,2.8,r'$\ln\tau$'),
        (1,.015,4e-10,r'$\tau^3$'),
        (1,24,1.15e-2,r'$\tau$'),
        (1,3e5,.16,r'$\ln\tau$'),
        (2,.014,.36,r'$1/2-A\tau^2$'),
        (2,25,.25,r'$\tau^{-1/3}$'),
        (2,2e5,.049,r'$\tau^{-1/12}$')
    ]
    for i,x,y,label in labels:
        axs[i].text(x,y,label,fontsize=11,color='#222222',ha='center',va='center',
                    bbox=dict(facecolor='white',edgecolor='none',alpha=.0,pad=1.5))
    for ax,tag in zip(axs,['(a)','(b)','(c)']):
        ax.text(.013,.91,tag,transform=ax.transAxes,fontweight='bold')
    from matplotlib.lines import Line2D
    handles=[
        Line2D([0],[0],color='.28',lw=2.1,label='Numerical dynamics'),
        Line2D([0],[0],color='#252525',lw=1.35,ls='--',label='Asymptotic laws')
    ]
    axs[0].legend(handles=handles,loc='upper left',bbox_to_anchor=(.055,.99),
                  frameon=False,ncol=2,columnspacing=1.4,handlelength=2.5)
    axs[-1].set_xlabel(r'$\tau$')
    for x,label in [(10**(-1.5),'Sudden'),(10**1.5,'Intermediate'),(10**5.5,'Slow switching')]:
        axs[0].text(x,1.06,label,transform=axs[0].get_xaxis_transform(),ha='center',va='bottom',fontsize=10,fontweight='medium')
    fig.subplots_adjust(left=.115,right=.98,top=.935,bottom=.085)
    fig.savefig(OUT/'KZUD_scalings_tau_labels.pdf',bbox_inches='tight')
    fig.savefig(OUT/'KZUD_scalings_tau_labels.png',dpi=240,bbox_inches='tight')
if __name__=='__main__':
    main()
