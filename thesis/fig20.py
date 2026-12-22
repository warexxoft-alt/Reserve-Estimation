import os,sys,numpy as np,pandas as pd,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0,'.'); from core import io as cio, style
style.apply_mpl(); P=style.panel
r=pd.read_csv('../multi/LOWO_density.csv'); wells=['S26','S30','S32','S13']; mods=['Gardner','Train-mean','Ridge','ExtraTrees']; cols=['0.85','0.6','0.35','white']; hat=['','','','//']
fig,ax=plt.subplots(1,3,figsize=(20,5.6))
for j,(m,metric,yl) in enumerate([(0,'RMSE','RMSE (g/cc)'),(1,'R2','R²')]):
    for i,md in enumerate(mods):
        v=[r[(r.held_out_well==w)&(r.model==md)][metric].values[0] for w in wells]
        ax[j].bar(np.arange(4)+i*0.2-0.3,v,0.2,color=cols[i],edgecolor='black',lw=1.5,hatch=hat[i],label=md)
    ax[j].set_xticks(range(4)); ax[j].set_xticklabels(['Soku-26\n(n=11,010)','Soku-30\n(n=10,602)','Soku-32\n(n=8,868)','Soku-13\n(n=1,372)']); ax[j].set_ylabel(yl); P(ax[j],'ab'[j])
    if j==1: ax[j].axhline(0,color='black',lw=1.5)
ax[0].legend(frameon=False,loc='upper left')
chk=pd.DataFrame([(12040,2930),(12240,2969),(12440,3003),(12640,3038),(12840,3073),(13039,3105),(13239,3146),(13438,3178)],columns=['z','t'])
iv=1e6/(np.diff(chk.z)/(np.diff(chk.t)/2000)); mid=(chk.z[1:].values+chk.z[:-1].values)/2
df,_=cio.read_las('data/Soku_13las.las'); d=df.DTC_JN.dropna()
lg=[d.loc[a:b].mean() for a,b in zip(chk.z[:-1],chk.z[1:])]
ax[2].plot(mid,iv,'o-',color='black',lw=1.5,mfc='white',label='Checkshot interval'); ax[2].plot(mid,lg,'s-',color='0.4',lw=1.5,label='Log DTC (mean per interval)')
ax[2].set_xlabel('Depth (ft)'); ax[2].set_ylabel('Slowness (µs/ft)'); ax[2].legend(frameon=False); P(ax[2],'c')
fig.savefig('thesis/fig/Fig4_20_crosswell.png',dpi=400,bbox_inches='tight'); print(np.corrcoef(iv,lg)[0,1], np.mean(iv-np.array(lg)), np.sqrt(np.mean((iv-np.array(lg))**2)))
