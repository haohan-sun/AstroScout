"""Controlled model contrast: no real astrophysical class labels."""
import argparse,json,random,math,statistics
from pathlib import Path
from astroscout.early_evidence import score
def run(n=500):
    rng=random.Random(20261203)
    out={}
    for kind in ("quiet","persistent","faint_persistent"):
        for mode in ("signed","censored"):
            vals=[];weak=[];available=0
            for i in range(n):
                anchor=100+rng.gauss(0,8)
                mu={"quiet":0,"persistent":100,"faint_persistent":20}[kind]
                prior=[]
                for j in range(3):
                    s=rng.uniform(6,25);y=rng.gauss(mu,s)
                    if mode=="signed":prior.append((y,s,False))
                    elif abs(y)<5*s:prior.append((5*s,s,True))
                    # This limit-only experiment omits detected epochs on purpose.
                if not prior:continue
                available+=1
                result=score(anchor,8,prior)
                vals.append(result["log_likelihood_ratio"])
                weak.append(result["alternative_contrasts"]["0.2"])
            out[kind+"_"+mode]={"total":n,"available":available,"positive_contrast":sum(v>0 for v in vals),
                                  "strong_contrast":sum(v>math.log(100) for v in vals),
                                  "median":statistics.median(vals) if vals else None,
                                  "strong_vs_faint_persistent":sum(v>math.log(100) for v in weak)}
    return {"seed":20261203,"groups":out,"scope":"synthetic anchor/prior model stress; censored-only selection omits detections, not a calibrated classifier"}
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    result=run();a.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8");print(json.dumps(result))
if __name__=="__main__":main()
