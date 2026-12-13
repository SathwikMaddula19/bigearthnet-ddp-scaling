"""
make_charts.py
CSYE7105 Team 9 - Sathwik Reddy Maddula

Builds all report/presentation charts from the per-epoch results CSV written by
train_ddp.py. Steady-state numbers use epochs >= 1 (epoch 0 includes cold-storage reads).

Usage:
    python make_charts.py --results /home/maddula.s/bigearth/results/results.csv \
                          --out /home/maddula.s/bigearth/charts
"""
import argparse, os
import numpy as np
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="/home/maddula.s/bigearth/results/results.csv")
ap.add_argument("--out", default="/home/maddula.s/bigearth/charts")
args, _ = ap.parse_known_args()
os.makedirs(args.out, exist_ok=True)
def out(name): return os.path.join(args.out, name)
plt.rcParams.update({"font.size": 12, "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
C1, C2, C3 = "#4C72B0", "#DD8452", "#55A868"

df = pd.read_csv(args.results)
ss = df[df.epoch >= 1].groupby("run_name").agg(time=("epoch_time_s","mean"), wait=("data_wait_s","mean"),
        comp=("compute_s","mean"), thr=("throughput_img_s","mean"), mem=("peak_mem_gb","mean")).reset_index()
S = ss.set_index("run_name")
def t(r): return S.loc[r,"time"]

# 1 Speedup per configuration
pairs = [("FP32, batch 128\n(4 workers/GPU)","base_h5_g1","base_h5_g2"),
         ("Equal total\nworkers (4)","base_h5_g1","w2_h5_g2"),
         ("Batch 256","bs256_h5_g1","bs256_h5_g2"),
         ("AMP","amp_h5_g1","amp_h5_g2"),
         ("Raw files\n(5k)","raw5k_g1","raw5k_g2")]
labels=[p[0] for p in pairs]; sp=[t(a)/t(b) for _,a,b in pairs]
fig,ax=plt.subplots(figsize=(9,5))
bars=ax.bar(labels,sp,color=[C1,C1,C1,C1,C2])
ax.axhline(2,ls="--",color="gray"); ax.text(4.4,2.04,"ideal (2×)",color="gray",ha="right")
for b,v in zip(bars,sp): ax.text(b.get_x()+b.get_width()/2,v+0.05,f"{v:.2f}×\n({v/2*100:.0f}%)",ha="center",fontsize=10,bbox=dict(facecolor="white",edgecolor="none",pad=1))
ax.set_ylabel("Speedup (1 GPU → 2 GPUs)"); ax.set_ylim(0,2.5)
ax.set_title("DDP speedup on 2 × V100-SXM2 by configuration")
plt.tight_layout(); plt.savefig(out("01_speedup_by_config.png")); plt.close()

# 2 Throughput 1 vs 2 GPUs
grp=[("FP32 b128","base_h5_g1","base_h5_g2"),("Batch 256","bs256_h5_g1","bs256_h5_g2"),("AMP","amp_h5_g1","amp_h5_g2")]
x=np.arange(len(grp)); w=0.35
g1=[S.loc[a,"thr"] for _,a,_ in grp]; g2=[S.loc[b,"thr"] for _,_,b in grp]
fig,ax=plt.subplots(figsize=(8,5))
b1=ax.bar(x-w/2,g1,w,label="1 GPU",color=C1); b2=ax.bar(x+w/2,g2,w,label="2 GPUs",color=C2)
for bb in list(b1)+list(b2): ax.text(bb.get_x()+bb.get_width()/2,bb.get_height()+100,f"{bb.get_height():,.0f}",ha="center",fontsize=10)
ax.set_xticks(x,[g[0] for g in grp]); ax.set_ylabel("Training throughput (images/s)")
ax.set_title("Throughput: 1 vs 2 GPUs (steady-state epochs)"); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(out("02_throughput_1v2.png")); plt.close()

# 3 Epoch time breakdown data wait vs compute
runs=[("1 GPU","base_h5_g1"),("2 GPUs","base_h5_g2"),("2 GPUs\n(equal workers)","w2_h5_g2"),("1 GPU AMP","amp_h5_g1"),("2 GPUs AMP","amp_h5_g2")]
fig,ax=plt.subplots(figsize=(9,5))
comp=[S.loc[r,"comp"] for _,r in runs]; wait=[S.loc[r,"wait"] for _,r in runs]
ax.bar([a for a,_ in runs],comp,label="Compute (incl. gradient sync)",color=C1)
ax.bar([a for a,_ in runs],wait,bottom=comp,label="Waiting for data",color=C2)
for i,(c,wt) in enumerate(zip(comp,wait)): ax.text(i,c+wt+0.8,f"{c+wt:.1f} s",ha="center",fontsize=10)
ax.set_ylabel("Epoch time (s)"); ax.set_title("Where epoch time goes (steady state, 160k images)"); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(out("03_epoch_time_breakdown.png")); plt.close()

# 4 Raw vs HDF5
fig,axs=plt.subplots(1,2,figsize=(10,4.5))
names=["Raw GeoTIFF\n(1 GPU)","HDF5\n(1 GPU)","Raw GeoTIFF\n(2 GPUs)"]
rr=["raw5k_g1","h5_5k_g1","raw5k_g2"]; cols=[C2,C1,C2]
thr=[S.loc[r,"thr"] for r in rr]
b=axs[0].bar(names,thr,color=cols)
for bb,v in zip(b,thr): axs[0].text(bb.get_x()+bb.get_width()/2,v+50,f"{v:,.0f}",ha="center")
axs[0].set_ylabel("Images/s"); axs[0].set_title("Throughput (5,000 patches)")
pct=[S.loc[r,"wait"]/S.loc[r,"time"]*100 for r in rr]
b=axs[1].bar(names,pct,color=cols)
for bb,v in zip(b,pct): axs[1].text(bb.get_x()+bb.get_width()/2,v+1.5,f"{v:.0f}%",ha="center")
axs[1].set_ylabel("% of epoch spent waiting for data"); axs[1].set_ylim(0,105); axs[1].set_title("GPU idle time (data wait)")
fig.suptitle("Raw small files vs packed HDF5",fontsize=13)
plt.tight_layout(); plt.savefig(out("04_raw_vs_hdf5.png")); plt.close()

# 5 Workers
wk=pd.DataFrame({"w":[0,2,4,8],"r":["w0_h5_g1","w2_h5_g1","base_h5_g1","w8_h5_g1"]})
e1=df[df.epoch==1].set_index("run_name")
wk["thr"]=[e1.loc[r,"throughput_img_s"] for r in wk.r]; wk["wait"]=[e1.loc[r,"data_wait_s"]/e1.loc[r,"epoch_time_s"]*100 for r in wk.r]
fig,ax=plt.subplots(figsize=(8,5))
ax.plot(wk.w,wk.thr,"o-",color=C1,lw=2,label="Throughput")
for a,b_ in zip(wk.w,wk.thr): ax.annotate(f"{b_:,.0f}",(a,b_),textcoords="offset points",xytext=(0,8),ha="center",fontsize=10)
ax.set_xlabel("DataLoader workers (1 GPU)"); ax.set_ylabel("Images/s",color=C1); ax.set_xticks([0,2,4,8])
ax2=ax.twinx(); ax2.plot(wk.w,wk.wait,"s--",color=C2,lw=2,label="Data wait %"); ax2.set_ylabel("% of epoch waiting for data",color=C2)
ax2.spines["top"].set_visible(False)
ax.set_title("Effect of DataLoader workers (epoch 1)")
plt.tight_layout(); plt.savefig(out("05_dataloader_workers.png")); plt.close()

# 6 AMP and batch size (1 GPU)
fig,axs=plt.subplots(1,2,figsize=(10,4.5))
n=["FP32","AMP"]; v=[S.loc["base_h5_g1","thr"],S.loc["amp_h5_g1","thr"]]; m=[S.loc["base_h5_g1","mem"],S.loc["amp_h5_g1","mem"]]
b=axs[0].bar(n,v,color=[C1,C3])
for bb,val,mm in zip(b,v,m): axs[0].text(bb.get_x()+bb.get_width()/2,val+80,f"{val:,.0f} img/s\n{mm:.2f} GB",ha="center",fontsize=10)
axs[0].set_ylim(0,6500); axs[0].set_ylabel("Images/s"); axs[0].set_title("Mixed precision (1 GPU)")
bs=["64","128","256"]; rr=["bs64_h5_g1","base_h5_g1","bs256_h5_g1"]
v=[S.loc[r,"thr"] for r in rr]; m=[S.loc[r,"mem"] for r in rr]
b=axs[1].bar(bs,v,color=C1)
for bb,val,mm in zip(b,v,m): axs[1].text(bb.get_x()+bb.get_width()/2,val+60,f"{val:,.0f}\n{mm:.2f} GB",ha="center",fontsize=10)
axs[1].set_ylim(0,4300); axs[1].set_xlabel("Batch size per GPU"); axs[1].set_ylabel("Images/s"); axs[1].set_title("Batch size (1 GPU)")
plt.tight_layout(); plt.savefig(out("06_amp_and_batch.png")); plt.close()

# 7 Cold vs warm epochs
rr=[("1 GPU","base_h5_g1"),("2 GPUs","base_h5_g2"),("1 GPU AMP","amp_h5_g1"),("2 GPUs AMP","amp_h5_g2")]
e0=df[df.epoch==0].set_index("run_name")
x=np.arange(len(rr)); w=0.35
cold=[e0.loc[r,"epoch_time_s"] for _,r in rr]; warm=[S.loc[r,"time"] for _,r in rr]
fig,ax=plt.subplots(figsize=(8,5))
b1=ax.bar(x-w/2,cold,w,label="Epoch 0 (cold storage)",color=C2); b2=ax.bar(x+w/2,warm,w,label="Epochs 1–2 (cached)",color=C1)
for bb in list(b1)+list(b2): ax.text(bb.get_x()+bb.get_width()/2,bb.get_height()+2,f"{bb.get_height():.0f}s",ha="center",fontsize=10)
ax.set_xticks(x,[a for a,_ in rr]); ax.set_ylabel("Epoch time (s)"); ax.set_title("Cold-start I/O: first epoch vs cached epochs"); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(out("07_cold_vs_warm.png")); plt.close()

# Summary table csv
rows=[]
for lab,a,b in pairs:
    rows.append([lab.replace("\n"," "),round(t(a),2),round(t(b),2),round(t(a)/t(b),2),round(t(a)/t(b)/2*100,1)])
rows.append(["FP32 b128, vs 1 GPU 8 workers",round(t("w8_h5_g1"),2),round(t("base_h5_g2"),2),round(t("w8_h5_g1")/t("base_h5_g2"),2),round(t("w8_h5_g1")/t("base_h5_g2")/2*100,1)])
pd.DataFrame(rows,columns=["configuration","time_1gpu_s","time_2gpu_s","speedup","efficiency_pct"]).to_csv(out("speedup_summary.csv"),index=False)
print(pd.read_csv(out("speedup_summary.csv")).to_string())
