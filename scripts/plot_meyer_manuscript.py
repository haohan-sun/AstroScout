"""Render observed native FITS and median residuals with post-search labels."""
import argparse,json
from pathlib import Path
import numpy as np
from astroscout.sungrazer import load

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fits",type=Path,required=True)
    p.add_argument("--labels",type=Path,required=True)
    p.add_argument("--replay",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    replay=json.loads(a.replay.read_text(encoding="utf-8"))
    tracks=[r for r in replay["matched"] if r["pass"]=="c2_edge_weak" and r["matches"]==6]
    track=tracks[0]["track"]["observations"]
    truth={r["fits"]:r for r in json.loads(a.labels.read_text(encoding="utf-8"))}
    expected={v["name"]:v["sha256"] for g in replay["groups"] for v in g["frames"]}
    frames={name:load(a.fits/name,"c2") for name in expected}
    if any(f.digest!=expected[n] for n,f in frames.items()):raise ValueError("FITS hash mismatch")
    bg=np.nanmedian(np.stack([f.data for f in frames.values()]),axis=0)
    selected=[track[i] for i in (0,2,5)]
    fig,axes=plt.subplots(2,3,figsize=(7.1,4.9))
    for j,o in enumerate(selected):
        f=frames[o["frame"]];lab=truth[o["frame"]]
        if f.digest!=o["sha256"] or f.digest!=lab["fits_sha256"]:raise ValueError("label identity mismatch")
        x,y=lab["x0_native"],lab["y0_native"];px,py=o["x_fits_1based"]-1,o["y_fits_1based"]-1
        xmin=max(0,min(int(x)-14,f.data.shape[1]-29));xmax=xmin+29
        ymin=max(0,min(int(y)-14,f.data.shape[0]-29));ymax=ymin+29
        if xmin<0 or ymin<0 or xmax>f.data.shape[1] or ymax>f.data.shape[0]:raise ValueError("crop bounds")
        for i,img in enumerate((f.data,f.data-bg)):
            ax=axes[i,j];crop=img[ymin:ymax,xmin:xmax]
            if i==0:lo,hi=np.nanpercentile(crop,[2,99.5]);cmap="gray"
            else:
                hi=float(np.nanpercentile(abs(crop-np.nanmedian(crop)),98));lo=-hi;cmap="gray"
            ax.imshow(crop,cmap=cmap,vmin=lo,vmax=hi,origin="lower",extent=(xmin-.5,xmax-.5,ymin-.5,ymax-.5),interpolation="nearest")
            ax.add_patch(Circle((x,y),4.3,fill=False,color="#FFB14E",linewidth=1.2))
            # Four short ticks leaving the candidate center visible.
            ax.plot([px-6,px-3],[py,py],color="#4EC9F5",lw=1.2);ax.plot([px+3,px+6],[py,py],color="#4EC9F5",lw=1.2)
            ax.plot([px,px],[py-6,py-3],color="#4EC9F5",lw=1.2);ax.plot([px,px],[py+3,py+6],color="#4EC9F5",lw=1.2)
            ax.set_xticks([]);ax.set_yticks([])
            if i==0:ax.set_title(o["utc"][11:19]+" UTC",fontsize=9)
    axes[0,0].set_ylabel("Native FITS",fontsize=9)
    axes[1,0].set_ylabel("Median residual",fontsize=9)
    fig.subplots_adjust(left=.09,right=.99,bottom=.04,top=.94,wspace=.035,hspace=.06)
    if a.output.exists():raise ValueError("output exists")
    fig.savefig(a.output,dpi=220,bbox_inches="tight",pad_inches=.06)
    plt.close(fig)
if __name__=="__main__":main()
