"""5일 프로토타입 분석 (2026.12.8 연구계획 발표 자료의 수치·그래프 재현용)

데이터
- data/train_raw.csv                 : 12/3~5 도착편 (공항공사 GW API, export_data.py로 받은 원본)
- data/pc_snapshots_20261206.csv     : 12/6 PC 수집기 10분 간격 64회 스냅샷
- data/eta_log/2026/12/**/*.csv      : GitHub Actions 자동 수집 스냅샷 (12/6~)
  → 12/6·12/7은 편별로 SNAPSHOT_CUTOFF 이전의 마지막 스냅샷을 사용

설계
- 공동운항(codeshare=Y) 중복 제외: 12/3~5는 codeshare 열, 12/6~7은 12/3~5의 공동운항 편명 목록으로 판별
- 학습 12/3(목)~12/6(일), 지연 180분 이상 제외 / 평가 12/7(월)
- 선행 도착편 지연: 예정 도착 70분 전까지 이미 도착한 같은 항공사 편의 지연 (미래 정보 차단, 없으면 0)
- 요일 대신 주말 여부 (평가일 월요일이 학습 기간에 없음)
- 기준선 '예정시각 기준' = 모든 편 지연 0 예측. 12/6 스냅샷에서 도착 전 공식 예상시각 = 예정시각이었으므로
  공식 정보의 대리 지표로 사용 (예비)
- 검정: 편별 절대오차 윌콕슨 단측 (모델 오차 < 기준선 오차)

실행: python analysis/analyze_5day.py   (결과는 화면 출력 + analysis/figures_5day/ + data/arrivals_5day.csv)
"""
import glob, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from scipy.stats import wilcoxon

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, '..', 'data')
OUT = os.path.join(BASE, 'figures_5day'); os.makedirs(OUT, exist_ok=True)
SNAPSHOT_CUTOFF = '2026-12-07 20:46:59'   # 발표 자료 기준 시점 (이후 수집분은 재현에서 제외)
TRAIN_DAYS = ['20261203', '20261204', '20261205', '20261206']; TEST_DAY = '20261207'

# ---------- 1. 데이터 결합 ----------
t = pd.read_csv(os.path.join(DATA, 'train_raw.csv'), dtype=str, encoding='utf-8-sig')
cs_ids = set(t[t.codeshare.str.strip() == 'Y'].flightid)
A = t[t._date.isin(['20261203', '20261204', '20261205'])]
A = pd.DataFrame(dict(day=A._date, flightid=A.flightid, airline=A.airline, direction=A._direction,
                      sch=A.scheduledatetime, est=A.estimateddatetime, rmk=A.rmkkor.str.strip(),
                      cs=A.codeshare.str.strip()))
# 발표 수치와 똑같이 재현하려면 파일을 아래 순서로 읽어야 한다.
# (선행편 지연은 '예측 70분 전까지 도착한 같은 항공사 편 중 예정시각이 가장 늦은 편'이며,
#  예정시각이 같은 편이 둘 이상이면 행 순서상 마지막 편을 쓴다 → 행 순서가 결과에 영향.
#  본 연구에서는 실제 도착 순서로 정의를 고정할 예정)
ORDERED = ['2026/12/07/eta_20261207_0554.csv', '2026/12/07/eta_20261207_2046.csv',
           '2026/12/07/eta_20261207_1117.csv', '2026/12/06/eta_20261206_2134.csv']
later = sorted(set(glob.glob(os.path.join(DATA, 'eta_log', '2026', '12', '*', 'eta_*.csv'))) -
               {os.path.join(DATA, 'eta_log', *f.split('/')) for f in ORDERED})
snap_files = [os.path.join(DATA, 'pc_snapshots_20261206.csv')] + \
    [os.path.join(DATA, 'eta_log', *f.split('/')) for f in ORDERED] + later
S = pd.concat([pd.read_csv(f, dtype=str, encoding='utf-8-sig') for f in snap_files], ignore_index=True)
S = S[S.collected_at <= SNAPSHOT_CUTOFF]
S['day'] = S.scheduledatetime.str[:8]
S = S[S.day.isin(['20261206', '20261207'])].sort_values('collected_at') \
     .drop_duplicates(['day', 'flightid', 'direction'], keep='last')
S = pd.DataFrame(dict(day=S.day, flightid=S.flightid, airline=S.airline, direction=S.direction,
                      sch=S.scheduledatetime, est=S.estimateddatetime, rmk=S.rmkKor.str.strip(),
                      cs=np.where(S.flightid.isin(cs_ids), 'Y', 'N')))
D = pd.concat([A, S], ignore_index=True)
D['sch'] = pd.to_datetime(D.sch, format='%Y%m%d%H%M')
D['est'] = pd.to_datetime(D.est, format='%Y%m%d%H%M', errors='coerce')
D['delay_min'] = (D.est - D.sch).dt.total_seconds() / 60
a = D[(D.rmk == '도착') & D.delay_min.notna() & (D.cs == 'N')].copy()
print('도착편(공동운항 제외) 날짜별:', a.groupby('day').size().to_dict(), '합계', len(a))

# ---------- 2. 변수 ----------
a['sched_hour'] = a.sch.dt.hour
a['weekend'] = (a.sch.dt.dayofweek >= 5).astype(int)
def _prev(g):
    g = g.sort_values('sch'); out = []
    for _, r in g.iterrows():
        p = g[(g.sch < r.sch) & (g.est <= r.sch - pd.Timedelta(minutes=70))]
        out.append(p.delay_min.iloc[-1] if len(p) else 0)
    return pd.Series(out, index=g.index)
a['prev_delay'] = a.groupby(['day', 'airline'], group_keys=False).apply(_prev)
CAT = ['airline', 'direction']; NUM = ['sched_hour', 'weekend', 'prev_delay']
# 합친 5일 도착편을 파일로 저장 (data/arrivals_5day.csv)
_o = a.assign(구분=np.where(a.day == TEST_DAY, '평가', np.where(a.delay_min >= 180, '제외(180분+)', '학습')))
_o = _o.sort_values(['day', 'sch', 'direction', 'flightid'])
_o.assign(scheduled=_o.sch.dt.strftime('%Y-%m-%d %H:%M'), actual_arrival=_o.est.dt.strftime('%Y-%m-%d %H:%M'))[
    ['day', 'flightid', 'airline', 'direction', 'scheduled', 'actual_arrival', 'delay_min',
     'sched_hour', 'weekend', 'prev_delay', '구분']].to_csv(
    os.path.join(DATA, 'arrivals_5day.csv'), index=False, encoding='utf-8-sig')

# ---------- 3. 학습·평가 ----------
tr = a[a.day.isin(TRAIN_DAYS) & (a.delay_min < 180)]; te = a[a.day == TEST_DAY]
y = te.delay_min.values; late = y >= 30; base = np.zeros(len(y))
print(f'학습 {len(tr)}편 · 평가 {len(te)}편 (30분 미만 {(~late).sum()} · 30분 이상 {late.sum()})')
models = {'선형회귀': LinearRegression(),
          '랜덤포레스트': RandomForestRegressor(n_estimators=200, random_state=42),
          'XGBoost': XGBRegressor(n_estimators=200, max_depth=4, random_state=42)}
def metrics(v):
    pr = v >= 30; tp = (pr & late).sum()
    P = tp / pr.sum() * 100 if pr.sum() else np.nan; R = tp / late.sum() * 100
    F = 2 * P * R / (P + R) if P == P and P + R > 0 else np.nan
    e = np.abs(v - y)
    return dict(전체=e.mean(), 미만30=e[~late].mean(), 이상30=e[late].mean(), F1=F)
rows = [dict(모델='예정시각 기준', **metrics(base), p=np.nan)]; preds = {}; pipes = {}
for nm, m in models.items():
    pl = Pipeline([('prep', ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), CAT)],
                                              remainder='passthrough')), ('model', m)])
    pl.fit(tr[CAT + NUM], tr.delay_min); v = pl.predict(te[CAT + NUM]); preds[nm] = v; pipes[nm] = pl
    p = wilcoxon(np.abs(base - y), np.abs(v - y), alternative='greater').pvalue
    rows.append(dict(모델=nm, **metrics(v), p=p))
res = pd.DataFrame(rows)
print('\n평균 절대 오차(분) · F1 · 윌콕슨 p')
print(res.round({'전체': 1, '미만30': 1, '이상30': 1, 'F1': 1, 'p': 4}).to_string(index=False))

rf = pipes['랜덤포레스트']; fn = rf.named_steps['prep'].get_feature_names_out()
grp = {'airline': '항공사', 'direction': '방향', 'sched_hour': '예정 시간대', 'weekend': '주말 여부', 'prev_delay': '직전편 지연'}
imp = {}
for f, v in zip(fn, rf.named_steps['model'].feature_importances_):
    k = grp[next(k for k in grp if k in f)]; imp[k] = imp.get(k, 0) + v * 100
imp = dict(sorted(imp.items(), key=lambda x: -x[1]))
print('\n랜덤포레스트 변수 중요도(%):', {k: round(v, 1) for k, v in imp.items()})
lr = pipes['선형회귀']
print('선형회귀 절편', round(lr.named_steps['model'].intercept_, 2), '계수',
      {f.split('__')[1]: round(c, 2) for f, c in zip(lr.named_steps['prep'].get_feature_names_out(),
                                                     lr.named_steps['model'].coef_)})
bins = pd.cut(a.prev_delay, [-1000, 0, 15, 30, 60, 1000], labels=['정시·조기', '1~15분', '16~30분', '31~60분', '60분 이상'])
pb = a.groupby(bins).delay_min.agg(['size', 'mean'])
print('\n선행 도착편 지연별 다음 편 평균 지연:'); print(pb.round(1).to_string())
ex = te.assign(**{k: v for k, v in preds.items()})
print('\n예시 편:'); print(ex[ex.flightid == 'TW723'][['flightid', 'sch', 'prev_delay', 'delay_min'] + list(preds)].round(1).to_string(index=False))

# ---------- 4. 그래프 ----------
av = {f.name for f in fm.fontManager.ttflist}
plt.rcParams['font.family'] = next((n for n in ['Malgun Gothic', 'AppleGothic', 'Noto Sans CJK KR', 'Noto Sans CJK JP', 'NanumGothic'] if n in av), 'sans-serif')
plt.rcParams['axes.unicode_minus'] = False
NAVY, BLUE, LB, GR = '#14213D', '#2F7FD8', '#8FB3E6', '#B7C2D3'
fig, ax = plt.subplots(1, 4, figsize=(16, 4.5), sharex=True, sharey=True)
for a_, (k, v) in zip(ax, [('예정시각 기준', base)] + list(preds.items())):
    a_.axvline(30, color=GR, lw=.8); a_.plot([-40, 130], [-40, 130], '--', color=NAVY, lw=.8)
    a_.scatter(y, v, s=12, color=GR if k == '예정시각 기준' else LB)
    a_.set_title(f'{k} · 오차 {np.abs(v - y).mean():.1f}분'); a_.set_xlim(-30, 120); a_.set_ylim(-30, 130)
    a_.set_xlabel('실제 지연(분)')
ax[0].set_ylabel('예측 지연(분)'); fig.tight_layout(); fig.savefig(os.path.join(OUT, 'scatter.png'), dpi=150)
fig, a_ = plt.subplots(figsize=(9, 4)); x = np.arange(4); w = .36
a_.bar(x - w / 2, res['미만30'], w, color=GR, label='30분 미만 편'); a_.bar(x + w / 2, res['이상30'], w, color=BLUE, label='30분 이상 지연편')
a_.set_xticks(x, res['모델']); a_.set_ylabel('평균 절대 오차(분)'); a_.legend(frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'error_split.png'), dpi=150)
fig, a_ = plt.subplots(figsize=(8, 4)); k = list(imp)[::-1]
a_.barh(k, [imp[i] for i in k], color=[BLUE if i == '직전편 지연' else LB for i in k]); a_.set_xlabel('변수 중요도(%)')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'rf_importance.png'), dpi=150)
print('\n그래프 저장:', OUT)
