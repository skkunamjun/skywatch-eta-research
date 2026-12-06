"""프로토타입 검증 분석 (발표 자료의 모든 수치·그래프 재현용)

- 입력: data/train_raw.csv (export_data.py로 생성, 공항공사 GW API 2026.12.3~6)
- 학습: 12/3~12/4 도착편(지연 180분 이상 제외) / 평가: 12/5 도착편 전체
- 누출 차단: 직전편 지연은 '예측 70분 전까지 이미 도착한 같은 항공사 편'만 사용
- 출력: 모델별 MAE·RMSE·30분+ 재현율·윌콕슨 p, 산포도·변수 중요도·SHAP 그래프
실행: python analysis/analyze_prototype.py
"""
import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
import shap, os, sys
BASE=os.path.dirname(os.path.abspath(__file__))
_avail={f.name for f in fm.fontManager.ttflist}
plt.rcParams['font.family']=next((n for n in ['Malgun Gothic','AppleGothic','Noto Sans CJK KR','Noto Sans CJK JP','NanumGothic'] if n in _avail),'sans-serif'); plt.rcParams['axes.unicode_minus']=False
NAVY='#14213D'; BLUE='#2F7FD8'; GRAY='#9AA5B8'; LB='#8FB3E6'; GRID='#D5DDEA'; TXT='#4A5A75'
OUT=os.path.join(BASE,'figures')+os.sep
d=pd.read_csv(os.path.join(BASE,'..','data','train_raw.csv'),encoding='utf-8-sig')
d['scheduled_dt']=pd.to_datetime(d['scheduled_dt']); d['_date']=d['_date'].astype(str)
a=d[d.rmkkor.str.strip()=='도착'].dropna(subset=['delay_min']).copy()
a=a.sort_values(['_date','airline','scheduled_dt'])
a['sched_hour']=a.scheduled_dt.dt.hour; a['dow']=a.scheduled_dt.dt.dayofweek; a['direction']=a['_direction']
a['est']=pd.to_datetime(a['estimated_dt'])
def _safe(g):
    g=g.sort_values('scheduled_dt'); out=[]
    for _,r in g.iterrows():
        cut=r.scheduled_dt-pd.Timedelta(minutes=70)
        prev=g[(g.scheduled_dt<r.scheduled_dt)&(g.est<=cut)]
        out.append(prev.delay_min.iloc[-1] if len(prev) else 0)
    return pd.Series(out,index=g.index)
a['prev_delay']=a.groupby(['_date','airline'],group_keys=False).apply(_safe)
NUM=['sched_hour','dow','prev_delay']; CAT=['airline','direction']
def prep(): return ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CAT)],remainder='passthrough')
tr=a[a._date.isin(['20261203','20261204'])&(a.delay_min<180)]; te=a[a._date=='20261205']
X=lambda df: df[CAT+NUM]
models={'선형회귀':LinearRegression(),'Random Forest':RandomForestRegressor(n_estimators=200,random_state=42),'XGBoost':XGBRegressor(n_estimators=200,max_depth=4,random_state=42,verbosity=0)}
preds={'예정시각 기준':np.zeros(len(te))}; pipes={}
for k,m in models.items():
    p=Pipeline([('prep',prep()),('model',m)]).fit(X(tr),tr.delay_min); pipes[k]=p; preds[k]=p.predict(X(te))
y=te.delay_min.values; res=[]
for k,v in preds.items():
    late=y>=30
    res.append(dict(model=k,MAE=round(mean_absolute_error(y,v),1),RMSE=round(mean_squared_error(y,v)**.5,1),
      recall30=round(((v>=30)&late).sum()/late.sum()*100,1),n=len(y)))
from scipy.stats import wilcoxon
for r in res: r['p']=('-' if r['model']=='예정시각 기준' else round(wilcoxon(np.abs(y-preds[r['model']]),np.abs(y),alternative='less').pvalue,4))
R=pd.DataFrame(res); print(R.to_string()); print('train',len(tr),'test',len(te))
# scatter 2x2
lim=(-40,max(200,y.max()+5))
fig,ax=plt.subplots(2,2,figsize=(16,9),dpi=120,sharex=True,sharey=True)
cols={'예정시각 기준':GRAY,'선형회귀':LB,'Random Forest':BLUE,'XGBoost':LB}
for axx,(k,v) in zip(ax.flat,preds.items()):
    axx.scatter(y,v,s=28,alpha=.6,color=cols[k],edgecolor='none')
    axx.plot(lim,lim,'--',color=NAVY,lw=1.2); axx.set_xlim(lim); axx.set_ylim(-40,200)
    mae=R.set_index('model').loc[k,'MAE']
    axx.text(0.03,0.93,f'{k}   MAE {mae:.1f}분',transform=axx.transAxes,fontsize=17,fontweight='bold',color=NAVY,va='top')
    axx.grid(color=GRID,lw=.8); axx.tick_params(labelsize=14,colors=TXT)
    for s in axx.spines.values(): s.set_color(GRID)
fig.supxlabel('실제 지연 (분)',fontsize=17,color=TXT); fig.supylabel('예측 지연 (분)',fontsize=17,color=TXT)
fig.tight_layout(); fig.savefig(OUT+'scatter_4models.png',facecolor='white'); plt.close()
# RF importance aggregated
names={'prev_delay':'직전편 지연','sched_hour':'예정 시간대','dow':'요일','airline':'항공사','direction':'방향'}
rf=pipes['Random Forest']; fn=rf.named_steps['prep'].get_feature_names_out(); imp=rf.named_steps['model'].feature_importances_
agg={}
for f,v in zip(fn,imp):
    base=f.split('__')[1]; key=next((c for c in CAT if base.startswith(c+'_')),base); agg[names[key]]=agg.get(names[key],0)+v
s=pd.Series(agg).sort_values(); print(s)
fig,axx=plt.subplots(figsize=(16,9),dpi=120)
colors=[BLUE if i==len(s)-1 else LB for i in range(len(s))]
axx.barh(s.index,s.values*100,color=colors,height=.6)
for i,v in enumerate(s.values*100): axx.text(v+.5,i,f'{v:.0f}%',va='center',fontsize=18,color=NAVY,fontweight='bold')
axx.set_xlabel('변수 중요도 (%)',fontsize=17,color=TXT); axx.tick_params(labelsize=18,colors=TXT)
axx.grid(axis='x',color=GRID); [sp.set_visible(False) for sp in axx.spines.values()]
fig.tight_layout(); fig.savefig(OUT+'rf_importance.png',facecolor='white'); plt.close()
# XGB SHAP aggregated
xg=pipes['XGBoost']; Xt=xg.named_steps['prep'].transform(X(te)); sv=shap.TreeExplainer(xg.named_steps['model']).shap_values(Xt)
fn2=xg.named_steps['prep'].get_feature_names_out()
grp={}
for j,f in enumerate(fn2):
    base=f.split('__')[1]; key=next((c for c in CAT if base.startswith(c+'_')),base); grp.setdefault(names[key],[]).append(j)
S=pd.DataFrame({k:sv[:,v].sum(1) for k,v in grp.items()})
order=S.abs().mean().sort_values().index.tolist(); print(S.abs().mean().sort_values())
fv={'직전편 지연':te.prev_delay.values,'예정 시간대':te.sched_hour.values,'요일':te.dow.values}
fig,axx=plt.subplots(figsize=(16,9),dpi=120)
rng=np.random.default_rng(0)
for i,k in enumerate(order):
    yy=i+rng.uniform(-.25,.25,len(S))
    if k in fv:
        c=fv[k]; sc=axx.scatter(S[k],yy,c=c,cmap='coolwarm',s=22,alpha=.75,edgecolor='none')
    else: axx.scatter(S[k],yy,color=GRAY,s=22,alpha=.6,edgecolor='none')
axx.axvline(0,color=NAVY,lw=1); axx.set_yticks(range(len(order))); axx.set_yticklabels(order,fontsize=18,color=TXT)
axx.set_xlabel('예측 지연에 대한 기여 (분, SHAP)',fontsize=17,color=TXT); axx.tick_params(axis='x',labelsize=14,colors=TXT)
cb=plt.colorbar(sc,ax=axx,pad=.01); cb.set_label('변수 값 (낮음 → 높음)',fontsize=14,color=TXT); cb.set_ticks([])
axx.grid(axis='x',color=GRID); [sp.set_visible(False) for sp in axx.spines.values()]
fig.tight_layout(); fig.savefig(OUT+'xgb_shap.png',facecolor='white'); plt.close()
# prev_delay effect: mean delay by prev_delay bins (all arrived, for interpretation)
bins=pd.cut(a.prev_delay,[-100,0,15,30,60,1000],labels=['정시·조기','1~15분','16~30분','31~60분','60분+'])
print(a.groupby(bins).delay_min.agg(['count','mean']).round(1))
R.to_csv(OUT+'results.csv',index=False,encoding='utf-8-sig')
