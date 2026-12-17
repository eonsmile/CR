###############
# Strat Library
###############
# Strategy run*/run*Core bodies. Shared plumbing stays in QuantLib.
import UtilLib as ul
from UtilLib import SHARED_DICT
import PriceLib as pl
import streamlit as st
import numpy as np
import pandas as pd
import math
import pendulum
import pandas_ta_classic as ta
import pandas_market_calendars
from pathlib import Path

import QuantLib as ql

#########
# Scripts — AR live order (AR.py `l` / run*):
# Elite: TAA | Momentum: FRQ | US Broad MRs: COS,COS2,CUT,HAM,IBS,IBS2,IGQ,MTQ,RSS,WMR,YPS
# | Other MRs: COS3,HMR,JMR,KMR | SCI,VCA,VCA2,VCA3,VCA4,VCA5 | Cryptos: BCS,ETS | Etc: AHS,GEO,ZBT
# (GMR shelved 2026-11-21 → Lab/live-extras/GMRLib.py)
# (STK shelved 2026-11-28 → Lab/live-extras/STKLib.py)
# (NGS/SIS/WTS shelved 2026-12-11 → Lab/live-extras/*Lib.py; Alt1 retired)
# (SAA parked 2026-12-14 → Lab/live-extras/SAALib.py; 13 Dec Etc seat undone)
# (ETS name reused 2026-12-17 — was BNO Donch shelf; now ETH MAMA L/S)
# Core (not in AR): TPP — before Elite
#########

#####
# Core
#####
def runTPP(yrStart,multQ=1,multB=1,multG=1,multD=1,isSkipTitle=False):
  undQ = 'QQQ'
  undB = 'IEI'
  undG = 'GLD'
  undD = 'UUP'
  lookback = 32
  volTgt = .155
  maxWgt = 1.5
  ######
  script = 'TPP'
  if not isSkipTitle:
    st.header(script)
  ######
  dp, dw, dfDict, hv = ql.btSetup([undQ,undB,undG,undD],yrStart=yrStart-1)
  ratioDf = dp / dp.rolling(200).mean()
  isOkDf = (ratioDf >= 1) * 1
  wDf = (1 / hv) * isOkDf
  rDf = np.log(dp / dp.shift(1))
  for i in ql.endpoints(rDf):
    origin = i - lookback + 1
    if origin >= 0:
      prS = rDf.iloc[origin:(i + 1)].multiply(wDf.iloc[i], axis=1).sum(axis=1)
      pHv = ((prS ** 2).mean()) ** .5 * (252 ** .5)
      dw.iloc[i] = wDf.iloc[i] * volTgt / pHv
  dw[undQ]=dw[undQ]*multQ
  dw[undB]=dw[undB]*multB
  dw[undG]=dw[undG]*multG
  dw[undD]=dw[undD]*multD
  dw.clip(0, maxWgt, inplace=True)
  st.header('Prices')
  ql.stWriteDf(dp.tail())
  st.header('Ratios')
  ql.stWriteDf(ratioDf.round(3).tail())
  st.header('Weights')
  ql.dwTail(dw)
  ql.bt(script, dp, dw, yrStart)

#####
# Elite
#####
def _getGSBSignalS(df):
  hS = df['High']
  lS = df['Low']
  cS = df['Close']
  sma50S = cS.rolling(50).mean()
  atrS = ta.atr(hS, lS, cS, length=186)
  bandS = atrS * 3.1
  countS = 0
  for k in range(1, 240):
    countS += ((cS > lS.shift(k) - bandS) & (cS < hS.shift(k) + bandS)) * 1
  srSmoothS = (countS / 239 * 100).rolling(81).mean()
  qqeS = ql.EMA(ta.rsi(cS, length=14), 5)
  domD1S = pd.Series(df.index.day, index=df.index, dtype=float).shift(1)
  srD1S = srSmoothS.shift(1)
  qqeD1S = qqeS.shift(1)
  dS = qqeD1S.diff()
  risingPrevS = (sma50S.diff()>0).shift(1)
  lowerNowS = (domD1S.round(5) < srD1S.round(5)).rolling(5).sum()==5
  fallQqePrevS = (((dS<=0).rolling(3).sum()==3) & ((dS<0).rolling(3).sum()>=1)).shift(1)
  return (risingPrevS & lowerNowS & fallQqePrevS).rename('GSB') * 1.0

def _getTOMSignalS(df):
  """QS EOM calendar canary on SPY: +1 while in trade.

  Entry: calendar day 29/30/31 and day return < 0.
  Exit: two successive positive closes, or close >= entry * 1.01.
  """
  cS = df['Close']
  rS = cS.pct_change()
  isEntryS = (rS < 0) & cS.index.day.isin([29, 30, 31])
  stateS = pd.Series(0.0, index=cS.index, name='TOM')
  state = 0
  entryPx = np.nan
  upStreak = 0
  for i in range(len(stateS)):
    if state == 0 and bool(isEntryS.iloc[i]):
      state = 1
      entryPx = float(cS.iloc[i])
      upStreak = 0
    stateS.iloc[i] = state
    if state == 1:
      r = rS.iloc[i]
      if pd.notna(r) and r > 0:
        upStreak += 1
      else:
        upStreak = 0
      if float(cS.iloc[i]) >= entryPx * 1.01 or upStreak >= 2:
        state = 0
        entryPx = np.nan
        upStreak = 0
  return stateS

def _getGSSSignalS(idx, n=12):
  """GSS = SocGen gold year-end seasonal (name kept; was Xmas/NY 3d).

  Source: Société Générale commodity strategists (Kitco write-up 2026-12-08) —
  buy gold at the close of the 12th trading day before year-end; sell at the
  close of the 12th trading day after the new year starts (~Dec 15–16 →
  ~Jan 19–20). They cite ~19/26 years green, avg ~2.8% (stronger last decade).
  Adopted into TAA GLD booth as GSS 2026-12-09 (Lab dig vs old holiday GSS).

  Rule (n=12 default):
    Buy  at the close of the nth NYSE session before calendar year-end.
    Sell at the close of the nth NYSE session of the new year.
  Signal = 1 on every session from buy date through sell date inclusive
  (long through the sell close); 0 the next session onward.

  Daily exit: when today's GSS is 0 and yesterday's was 1, you exited at
  yesterday's close (the sell date). While GSS is 1, stay long the seasonal
  vote. NYSE calendar is used (not the truncated price index) and extends
  through Feb of next year so a live Dec/Jan run already knows buy+sell.
  """
  idx = pd.DatetimeIndex(idx)
  raw = idx
  if idx.tz is not None:
    idx = idx.tz_localize(None)
  norm = idx.normalize()
  today = pd.Timestamp(pendulum.now('America/New_York').to_date_string())
  anchor = max(pd.Timestamp(norm[-1]), today)
  # Need full YE sessions of anchor year + n sessions into next year
  horizon = pd.Timestamp(year=anchor.year + 1, month=2, day=15)
  cal = pandas_market_calendars.get_calendar('NYSE')
  span0 = (pd.Timestamp(norm[0]) - pd.Timedelta(days=20)).strftime('%Y-%m-%d')
  span1 = (horizon + pd.Timedelta(days=5)).strftime('%Y-%m-%d')
  sess = pd.DatetimeIndex([
    pd.Timestamp(x).normalize()
    for x in cal.schedule(start_date=span0, end_date=span1).index
  ])
  s = pd.Series(0.0, index=raw).rename('GSS Signal')
  years = sorted(set(sess.year) | set(norm.year) | {anchor.year, anchor.year + 1})
  for y in years:
    sessY = sess[sess.year == y]
    if len(sessY) < n:
      continue
    buy = sessY[-n]  # nth session before YE (YE itself = last of sessY)
    sessNext = sess[sess.year == y + 1]
    if len(sessNext) < n:
      continue  # incomplete next year — do not open a half-known window
    sell = sessNext[n - 1]  # nth session of new year
    on = (norm >= buy) & (norm <= sell)
    s.iloc[np.asarray(on)] = 1.0
  return s

def runTAACore(yrStart):
  # 2026-11-18: GLD booth /3→/4 + VT 0.25→0.285 + HI thr 0.96 (LOO recover)
  volTgt = .285
  maxWgt = 1.5
  etc=ul.spl('HYG,SPHB,SPLV,TIP,TRIN.INDX,NDX.INDX')
  dp, dw, dfDict, hv = ql.btSetup(ul.spl('SPY,IWM,IEI,GLD,UUP')+etc,yrStart=yrStart-1)
  for und2 in etc:
    dp = dp.drop(und2, axis=1)
    dw = dw.drop(und2, axis=1)
    hv = hv.drop(und2, axis=1)
  ##############
  # SPY canaries
  ##############
  # 1. BTC
  btcS = pl.getPriceHistoryCrypto('BTC', yrStart - 1)['Close'].rename('BTC')
  ratio50S_BTC = (btcS / btcS.rolling(50).mean()).rename('BTC Ratio 50D')
  isCanaryS_BTC = ql.applyDates(ratio50S_BTC > 1, dp).rename('BTC') * 1.0

  # 2. HYG
  hygS = ql.applyDates(dfDict['HYG']['Close'],dp)
  ratio100S_HYG = (hygS / ql.EMA(hygS, 100)).rename('HYG Ratio 100D')
  isCanaryS_HYG = (ratio100S_HYG > 1).rename('HYG') * 1.0

  # 3. SPHB/LV momentum
  def m(s):
    sum = 0
    for i in range(13):
      sum += s.shift(i * 21)
    return 13 * s / sum - 1
  #####
  sphbS = ql.applyDates(dfDict['SPHB']['Close'],dp)
  splvS = ql.applyDates(dfDict['SPLV']['Close'],dp)
  sphb_lv_ratio = sphbS / splvS
  isCanaryS_SPHB_LV = (m(sphb_lv_ratio) > 0).rename('SPHB_LV') * 1.0

  # 4. TIP
  cS_TIP = ql.applyDates(dfDict['TIP']['Close'],dp)
  momS_TIP = (cS_TIP.pct_change(21) + cS_TIP.pct_change(63) + cS_TIP.pct_change(126) + cS_TIP.pct_change(252)) / 4
  isCanaryS_TIP = (momS_TIP > 0).rename('TIP') * 1.0

  # 5. VIX — roll on native VIX sessions (alignS=None), then map signal to book calendar
  vixS = ql.getIndxCloseS('VIX', None, yrStart - 1)
  isCanaryS_VIX_Raw = (vixS < vixS.rolling(10).mean()).rename('VIX Raw') * 1.0
  isCanaryS_VIX = ql.applyDates(isCanaryS_VIX_Raw.rolling(3).sum() >= 2, dp).rename('VIX') * 1.0

  # 6. GSB
  isCanaryS_GSB = ql.applyDates(_getGSBSignalS(dfDict['SPY']), dp) * 1.0

  # 7. TOM (QS EOM cal: +1 while in SPY trade after neg day on cal 29/30/31)
  isCanaryS_TOM = ql.applyDates(_getTOMSignalS(dfDict['SPY']), dp) * 1.0

  # 8. TRIN (neg voter: SMA20 < 1 → -1 in the booth)
  trinS = ql.applyDates(dfDict['TRIN.INDX']['Close'], dp)
  isCanaryS_TRIN = (trinS.rolling(20).mean() < 1).rename('TRIN') * -1.0

  # 9. SPY_HI (neg voter: SPY Close within 2% of 63d high → -1 in the booth; dig 2026-11-08)
  spyHi63 = dfDict['SPY']['High'].rolling(63).max()
  isCanaryS_HI = ql.applyDates(
    dfDict['SPY']['Close'] >= spyHi63 * 0.98, dp).rename('SPY_HI') * -1.0

  # Voting
  spyVoteDf = pd.DataFrame({
    'BTC': isCanaryS_BTC,
    'HYG': isCanaryS_HYG,
    'SPHB_LV': isCanaryS_SPHB_LV,
    'TIP': isCanaryS_TIP,
    'VIX': isCanaryS_VIX,
    'GSB': isCanaryS_GSB,
    'TOM': isCanaryS_TOM,
    'TRIN': isCanaryS_TRIN,
    'SPY_HI': isCanaryS_HI,
  })
  spyVoteCountS = spyVoteDf.sum(axis=1).rename('SPY Votes')
  dw['SPY'] = (spyVoteCountS >= 3) * (spyVoteCountS / 3)

  #####
  # IWM
  #####
  ndxS = ql.applyDates(dfDict['NDX.INDX']['Close'],dp)
  isNDXOkS_IWM = ((ndxS < ndxS.rolling(5).max()).rolling(5).sum() == 5).rename('NDX Ok?') * 1
  ibsS_IWM = ql.getIbsS(dfDict['IWM'])
  isIBSOkS_IWM = (ibsS_IWM == ibsS_IWM.rolling(8).min()).rename('IBS Ok?') * 1
  cS_IWM = dfDict['IWM']['Close']
  ratio200S_IWM = (cS_IWM / cS_IWM.rolling(200).mean()).rename('IWM Ratio 200D')
  isEntryS_IWM = ql.applyDates((isNDXOkS_IWM==1) & (isIBSOkS_IWM==1) & (ratio200S_IWM>1), dp)
  dw['IWM'] = ql.getStateS_timestop(isEntryS_IWM, isEntryS_IWM*0, 8, isCleaned=True, isMonthlyRebal=True)

  #####
  # IEI
  #####
  idx = dw.index
  eomS = ql.getNYSEEomS(idx)
  dw['IEI'] = ((eomS >= 2) & (eomS <= 4))

  ##############
  # GLD canaries
  ##############
  m = lambda n: ql.applyDates(n, dw) * 1.0
  df = dfDict['GLD']
  hS, lS, cS = df['High'], df['Low'], df['Close']

  # 1. r150 (Close > SMA150)
  gldS = ql.applyDates(cS, dp)
  ratio150S_GLD = (gldS / gldS.rolling(150).mean()).rename('GLD Ratio 150D')
  isCanaryS_GLD_r150 = m(ratio150S_GLD > 1).rename('r150')

  # 2. GTS (breakout / IBS∩ADX thrust, minhold)
  ibsS = ql.getIbsS(df)
  adxS = ta.adx(hS, lS, cS, length=5)['ADX_5']
  isEntryS = (cS > hS.rolling(3).max().shift()) | ((ibsS < .15) & (adxS > 30))
  isExitS = (cS > hS.shift()) | ((cS > cS.shift()) & (cS.shift() > cS.shift(2)))
  gtsSignalS = ql.getStateS_minhold(isEntryS, isExitS, 1, isCleaned=False, isMonthlyRebal=False).rename('GTS Signal')
  isCanaryS_GLD_GTS = m(gtsSignalS).rename('GTS')

  # 3. GSS — SocGen year-end gold seasonal (n=12 sess before YE → n=12 into Jan)
  gssSignalS = _getGSSSignalS(df.index)
  isCanaryS_GLD_GSS = m(gssSignalS).rename('GSS')

  # 4. GLD Near HHV63? (neg voter: thr 0.96 → -1; dig 2026-11-18 LOO recover)
  isCanaryS_GLD_HI = ql.applyDatesBoolean(ql.getIsGLDNearHHV63S(df, thr=.96), dw) * -1.0

  # Voting
  gldVoteDf = pd.DataFrame({
    'r150': isCanaryS_GLD_r150,
    'GTS': isCanaryS_GLD_GTS,
    'GSS': isCanaryS_GLD_GSS,
    'GLD_HI': isCanaryS_GLD_HI,
  })
  gldVoteCountS = gldVoteDf.sum(axis=1).rename('GLD Votes')
  dw['GLD'] = (gldVoteCountS >= 1) * (gldVoteCountS / 4)

  #####
  # UUP
  #####
  uupS = ql.applyDates(dfDict['UUP']['Close'], dp)
  ratio50S_UUP = (uupS / uupS.rolling(50).mean()).rename('UUP Ratio 50D')
  dw['UUP'] = m(ratio50S_UUP > 1)

  #####
  stateDf=dw.astype(float).ffill()
  dw=ql.cleanS(dw,isMonthlyRebal=True)
  dw = (dw * volTgt / hv).clip(0, maxWgt)
  #####
  d=dict()
  d['dp']=dp
  d['dw']=dw
  d['stateDf']=stateDf
  d['btcS'] = btcS
  #####
  # SPY canaries
  #####
  d['spyVoteDf'] = spyVoteDf
  d['spyVoteCountS'] = spyVoteCountS
  d['isCanaryS_BTC'] = isCanaryS_BTC
  d['isCanaryS_HYG'] = isCanaryS_HYG
  d['isCanaryS_SPHB_LV'] = isCanaryS_SPHB_LV
  d['isCanaryS_TIP'] = isCanaryS_TIP
  d['isCanaryS_VIX_Raw'] = isCanaryS_VIX_Raw
  d['isCanaryS_VIX'] = isCanaryS_VIX
  d['isCanaryS_GSB'] = isCanaryS_GSB
  d['isCanaryS_TOM'] = isCanaryS_TOM
  d['isCanaryS_TRIN'] = isCanaryS_TRIN
  d['isCanaryS_HI'] = isCanaryS_HI
  #####
  # IWM
  d['isNDXOkS_IWM'] = isNDXOkS_IWM
  d['isIBSOkS_IWM'] = isIBSOkS_IWM
  d['ratio200S_IWM'] = ratio200S_IWM
  #####
  # GLD canaries
  d['gldVoteDf'] = gldVoteDf
  d['gldVoteCountS'] = gldVoteCountS
  d['isCanaryS_GLD_r150'] = isCanaryS_GLD_r150
  d['isCanaryS_GLD_GTS'] = isCanaryS_GLD_GTS
  d['isCanaryS_GLD_GSS'] = isCanaryS_GLD_GSS
  d['isCanaryS_GLD_HI'] = isCanaryS_GLD_HI
  d['ratio150S_GLD'] = ratio150S_GLD
  d['gtsSignal'] = gtsSignalS
  d['gssSignal'] = gssSignalS
  #####
  # UUP
  d['ratio50S_UUP']=ratio50S_UUP
  return d

def runTAA(yrStart, isSkipTitle=False):
  script = 'TAA'
  if not isSkipTitle:
    st.header(script)
  #####
  d=runTAACore(yrStart)
  dp=d['dp']
  st.header('Prices')
  ql.stWriteDf(ul.merge(dp,d['btcS'],how='inner').tail())
  st.header('SPY Canaries')
  ql.stWriteDf(ul.merge(
    d['spyVoteCountS'],
    d['isCanaryS_BTC'], d['isCanaryS_HYG'],
    d['isCanaryS_SPHB_LV'], d['isCanaryS_TIP'], d['isCanaryS_VIX_Raw'], d['isCanaryS_VIX'], d['isCanaryS_GSB'],
    d['isCanaryS_TOM'], d['isCanaryS_TRIN'], d['isCanaryS_HI'], how='inner').tail())
  st.header('IWM')
  ql.stWriteDf(ul.merge(d['isNDXOkS_IWM'],d['isIBSOkS_IWM'],d['ratio200S_IWM'].round(3),how='inner').tail())
  st.header('GLD Canaries')
  ql.stWriteDf(ul.merge(
    d['gldVoteCountS'],
    d['isCanaryS_GLD_r150'], d['isCanaryS_GLD_GTS'], d['isCanaryS_GLD_GSS'],
    d['isCanaryS_GLD_HI'], how='inner').tail())
  st.header('UUP')
  ql.stWriteDf(d['ratio50S_UUP'].round(3).to_frame().tail())
  st.header('States')
  ql.stWriteDf(d['stateDf'].tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

#####
# Momentum
#####
def runFRQCore(yrStart):
  # FRQ: QQQ Fri ∩ Close>Close[2] ∩ ratio>1 → fixed 2×; C→C 1-bar (signal close → next close).
  # Seated @b 2026-12-08 Momentum. Dig: Chinese HT5∩SMA long C→C.
  und = 'QQQ'
  size = 2.0
  dp, dw, dfDict, hv = ql.btSetup([und], yrStart=yrStart - 1)
  #####
  cS = dp[und]
  ratioS = (cS / cS.rolling(200).mean()).rename('Ratio')
  isUpS = cS > cS.shift(2)
  stateS = isUpS & (dp.index.dayofweek == 4) & (ratioS > 1)
  dw[und] = stateS * size
  dw = ql.cleanS(dw, isMonthlyRebal=True)
  d = dict()
  d['dp'] = dp
  d['dw'] = dw
  d['ratioS'] = ratioS
  return d

def runFRQ(yrStart, isSkipTitle=False):
  script = 'FRQ'
  if not isSkipTitle:
    st.header(script)
  #####
  d = runFRQCore(yrStart)
  st.header('Table')
  ql.stWriteDf(ul.merge(d['dp'].round(2), d['ratioS'].round(3), how='inner').tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

#####
# Sleeve Core/run defs: keep definition order = AR.py presentation (run*) order.
# Within each group, scripts are alphabetically sorted.
# Groups: Elite (TAA) | Momentum (FRQ) | US Broad MRs | Other MRs | Hedges | Etc.
# Parked WRS → Lab/live-extras/WRSLib.py (not in this file).
#####

#####
# US Broad MRs
#####
def runCOSCore(yrStart):
  # TMT | last5∩down∩ratio>1 | exact3∩ratio>1; outer ¬Fri → SPY ON ×2. Seated @a.
  # TMT = turnaround Mon/Tue (Connors). L3 = Legend fresh exact-3. SMA on seas+L3 only.
  und, size = 'SPY', 2
  df = pl.getPriceHistory(und, yrStart=yrStart - 1)
  oS, cS = df['Open'], df['Close']
  ibsS = ql.getIbsS(df)
  ratioS = (cS / cS.rolling(200).mean()).rename('Ratio')
  eomS = ql.getNYSEEomS(df.index)
  dow = df.index.dayofweek
  isTmtS = (
    (cS < oS) & (oS < cS.shift(2)) & (ibsS < .3) & (dow <= 1)
  ).fillna(False).rename('TMT?')
  isSeasonalS = (
    (eomS <= 5) & (cS < cS.shift(1)) & (ratioS > 1)
  ).fillna(False).rename('Seasonal?')
  isDownS = cS < cS.shift(1)
  # .eq/.ne treat NaN as not-True (no fillna downcast warning)
  isL3S = (
    isDownS.eq(True) & isDownS.shift(1).eq(True) & isDownS.shift(2).eq(True)
    & isDownS.shift(3).ne(True) & (ratioS > 1)
  ).rename('L3?')
  stateS = ((isTmtS | isSeasonalS | isL3S) & (dow != 4)).fillna(False).rename('State')
  #####
  dp, dw, px, dwI = ql.getOnCloseNextOpen(und, oS, cS, stateS, size, 'COS', yrStart)
  #####
  d = dict()
  d['dp'] = dp
  d['dw'] = dw
  d['dpIntraday'] = px
  d['dwIntraday'] = dwI
  d['df'] = df
  d['isTmtS'] = isTmtS
  d['isSeasonalS'] = isSeasonalS
  d['isL3S'] = isL3S
  d['stateS'] = stateS.astype(float)
  return d

def runCOS(yrStart, isSkipTitle=False):
  script = 'COS'
  if not isSkipTitle:
    st.header(script)
  #####
  d = runCOSCore(yrStart)
  st.header('Table')
  tableS = ul.merge(
    d['df']['Open'].round(2), d['df']['Close'].round(2),
    d['isTmtS'].astype(int), d['isSeasonalS'].astype(int), d['isL3S'].astype(int),
    d['stateS'], how='inner')
  ql.stWriteDf(tableS.tail())
  st.header('Weights')
  ql.dwTail(d['dwIntraday'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

def runCOS2Core(yrStart):
  # ATM-rush: dVOLI>dVIX ∩ dVOLI>2.5% ∩ ¬Fri ∩ SPY>-3% → SPY close→next open ×2.
  # Fixed 2 (Q+no VT). ¬Fri unlocks fixed2 MDD PASS (keep-Fri fixed2 FAIL ~17%).
  # Skip SPY≤−3% same-day: DD insurance 13.4→4.7; UPI 8.6→7.8 (2026-12-11).
  # Seated @b 2026-11-22; crash skip 2026-12-11. ^VOLI via Yahoo (from mid-2013).
  und, size, thr, crashThr = 'SPY', 2, .025, -.03
  spyDf = pl.getPriceHistory(und, yrStart=yrStart - 1)
  oS, cS = spyDf['Open'], spyDf['Close']
  spyRetS = cS.pct_change().rename('SPY%')
  voliS = ql.applyDates(
    pl.getPriceHistoryYahoo('^VOLI', yrStart=yrStart - 1)['Close'], cS).rename('VOLI')
  vixS = ql.getIndxCloseS('VIX', cS, yrStart - 1)
  dVoliS = voliS.pct_change().rename('dVOLI')
  dVixS = vixS.pct_change().rename('dVIX')
  stateS = (
    (dVoliS > dVixS) & (dVoliS > thr) & (spyDf.index.dayofweek != 4)
    & (spyRetS > crashThr)
  ).fillna(False).rename('State')
  df = ul.merge(
    voliS.rename('VOLI'),
    vixS.rename('VIX'),
    oS.rename('SPY Open'),
    cS.rename('SPY Close'),
    how='inner')
  #####
  dp, dw, px, dwI = ql.getOnCloseNextOpen(und, oS, cS, stateS, size, 'COS2', yrStart)
  #####
  d = dict()
  d['dp'] = dp
  d['dw'] = dw
  d['dpIntraday'] = px
  d['dwIntraday'] = dwI
  d['df'] = df
  d['dVoliS'] = dVoliS
  d['dVixS'] = dVixS
  d['spyRetS'] = spyRetS
  d['stateS'] = stateS.astype(float)
  return d

def runCOS2(yrStart, isSkipTitle=False):
  script = 'COS2'
  if not isSkipTitle:
    st.header(script)
  #####
  d = runCOS2Core(yrStart)
  st.header('Table')
  tableS = ul.merge(
    d['df']['VOLI'].round(2),
    d['df']['VIX'].round(2),
    d['df']['SPY Open'].round(2),
    d['df']['SPY Close'].round(2),
    (100 * d['spyRetS']).round(2).rename('SPY%'),
    d['dVoliS'].round(3), d['dVixS'].round(3),
    d['stateS'], how='inner')
  ql.stWriteDf(tableS.tail())
  st.header('Weights')
  ql.dwTail(d['dwIntraday'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

def runCUTCore(yrStart):
  # QQQ Cutler RSI3 cross<10 → exit C>priorC | TS5; VT 0.32 / maxWgt 1.5.
  # Seated @b 2026-11-18 (Lab CUT freeze; Harness PASS 2017+).
  und = 'QQQ'
  volTgt = .32
  maxWgt = 1.5
  dp, dw, dfDict, hv = ql.btSetup([und], yrStart=yrStart - 1)
  #####
  df = dfDict[und]
  cS = df['Close']
  cutS = ql.getCutlerRSIS(cS, n=3)
  isEntryS = (cutS < 10) & (cutS.shift(1) >= 10)
  isExitS = cS > cS.shift(1)
  stateS = ql.getStateS_timestop(isEntryS, isExitS, 5, isCleaned=True, isMonthlyRebal=True)
  dw[und] = stateS
  dw = (dw * volTgt / hv).clip(0, maxWgt)
  d = dict()
  d['dp'] = dp
  d['dw'] = dw
  d['dfDict'] = dfDict
  d['cutS'] = cutS
  return d

def runCUT(yrStart, isSkipTitle=False):
  script = 'CUT'
  if not isSkipTitle:
    st.header(script)
  #####
  d = runCUTCore(yrStart)
  st.header('Table')
  df = d['dfDict']['QQQ']
  ql.stWriteDf(ul.merge(df['Close'].round(2), d['cutS'].round(1), how='inner').tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

def runHAMCore(yrStart):
  # Harami Modified (HAM): SPY L/S Cτ0.40 · mild 1.5×ATR21 · hold1 SC;
  # stateS = isBullS*1 − isBearS*1 → cleanS; VT 0.32 / maxWgt 1.5.
  # Seated @b 2026-11-25 (ex-HRM rename; Lab freeze; ART 81).
  und = 'SPY'
  volTgt = .32
  maxWgt = 1.5
  tau, mildK, atrN = 0.40, 1.5, 21
  dp, dw, dfDict, hv = ql.btSetup([und], yrStart=yrStart - 1)
  #####
  df = dfDict[und]
  oS, hS, lS, cS = df['Open'], df['High'], df['Low'], df['Close']
  topS = pd.concat([oS, cS], axis=1).max(axis=1)
  botS = pd.concat([oS, cS], axis=1).min(axis=1)
  bodyS = (cS - oS).abs()
  midS = (topS.shift(1) + botS.shift(1)) / 2.0
  halfS = bodyS.shift(1) / 2.0
  isBodyInS = (
    (topS <= midS + halfS * (1 + tau)) & (botS >= midS - halfS * (1 + tau))
  ).fillna(False)
  isMildS = ((hS - lS) < mildK * (hS - lS).rolling(atrN).mean()).fillna(False)
  isBullS = (
    (cS.shift(1) < oS.shift(1)) & (cS > oS) & isBodyInS & isMildS
  ).fillna(False)
  isBearS = (
    (cS.shift(1) > oS.shift(1)) & (cS < oS) & isBodyInS & isMildS
  ).fillna(False)
  stateS = isBullS.astype(float) * 1.0 - isBearS.astype(float) * 1.0
  dw[und] = stateS
  dw = ql.cleanS(dw, isMonthlyRebal=True)
  dw = dw * (volTgt / hv).clip(0, maxWgt)
  d = dict()
  d['dp'] = dp
  d['dw'] = dw
  d['dfDict'] = dfDict
  return d

def runHAM(yrStart, isSkipTitle=False):
  script = 'HAM'
  if not isSkipTitle:
    st.header(script)
  #####
  d = runHAMCore(yrStart)
  st.header('Table')
  df = d['dfDict']['SPY']
  ql.stWriteDf(ul.merge(
    df['Open'].round(2), df['High'].round(2), df['Low'].round(2), df['Close'].round(2),
    how='inner',
  ).tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

def runIBSCore(yrStart):
  und = 'QQQ'
  volTgt = .225
  maxWgt = 1.5
  dp, dw, dfDict, hv = ql.btSetup([und],yrStart=yrStart-1)
  #####
  df = dfDict[und]
  ibsS = ql.getIbsS(df)
  isEntryS = ibsS < .1
  isExitS = (ibsS > .9) | (df['Close'] > df['High'].shift(1))
  stateS = ql.getStateS_timestop(isEntryS, isExitS, 7, isCleaned=True, isMonthlyRebal=True)
  dw[und] = stateS
  dw = (dw * volTgt / hv).clip(0, maxWgt)
  ql.dwAllOrNone(dw)
  d=dict()
  d['dp']=dp
  d['dw']=dw
  d['dfDict']=dfDict
  d['ibsS']=ibsS
  d['stateS']=stateS
  return d

def runIBS(yrStart,isSkipTitle=False):
  script = 'IBS'
  if not isSkipTitle:
    st.header(script)
  #####
  d=runIBSCore(yrStart)
  st.header('Table')
  df = d['dfDict']['QQQ']
  df2 = ul.merge(df['Close'].round(2), df['High'].round(2), df['Low'].round(2), d['ibsS'].round(3), how='inner')
  df2 = ul.merge(df2, d['stateS'].ffill(), how='inner')
  ql.stWriteDf(df2.tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

def runIBS2Core(yrStart):
  # IWM IBS twin: entry IBS<0.1; exit IBS>0.8 | hibreak; TS6;
  # VT 0.255 / maxWgt 1.5 — ql.bt MDD<15% (2026-11-04; was 0.258 at DD cap).
  und = 'IWM'
  volTgt = .255
  maxWgt = 1.5
  dp, dw, dfDict, hv = ql.btSetup([und],yrStart=yrStart-1)
  #####
  df = dfDict[und]
  ibsS = ql.getIbsS(df)
  isEntryS = ibsS < .1
  isExitS = (ibsS > .8) | (df['Close'] > df['High'].shift(1))
  stateS = ql.getStateS_timestop(isEntryS, isExitS, 6, isCleaned=True, isMonthlyRebal=True)
  dw[und] = stateS
  dw = (dw * volTgt / hv).clip(0, maxWgt)
  ql.dwAllOrNone(dw)
  d=dict()
  d['dp']=dp
  d['dw']=dw
  d['dfDict']=dfDict
  d['ibsS']=ibsS
  return d

def runIBS2(yrStart,isSkipTitle=False):
  script = 'IBS2'
  if not isSkipTitle:
    st.header(script)
  #####
  d=runIBS2Core(yrStart)
  st.header('Table')
  df = d['dfDict']['IWM']
  df2 = ul.merge(df['Close'].round(2), df['High'].round(2), df['Low'].round(2), d['ibsS'].round(3), how='inner')
  ql.stWriteDf(df2.tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

def runIGQCore(yrStart):
  # IGV signal → long QQQ. 5d<-7%; exit IGV C>priorH | TS5; VT 0.32 / maxWgt 1.5.
  # Seated @b 2026-11-19 (Lab IGQ freeze).
  und = 'QQQ'
  sig = 'IGV'
  volTgt = .32
  maxWgt = 1.5
  dp, dw, dfDict, hv = ql.btSetup([und, sig], yrStart=yrStart - 1)
  dp = dp.drop(sig, axis=1)
  dw = dw.drop(sig, axis=1)
  hv = hv.drop(sig, axis=1)
  #####
  df = dfDict[sig]
  cS = df['Close']
  r5S = cS.pct_change(5).rename('IGV 5d')
  isEntryS = r5S < -0.07
  isExitS = cS > df['High'].shift(1)
  stateS = ql.getStateS_timestop(isEntryS, isExitS, 5, isCleaned=True, isMonthlyRebal=True)
  dw[und] = stateS
  dw = (dw * volTgt / hv).clip(0, maxWgt)
  d = dict()
  d['dp'] = dp
  d['dw'] = dw
  d['dfDict'] = dfDict
  d['r5S'] = r5S
  return d

def runIGQ(yrStart, isSkipTitle=False):
  script = 'IGQ'
  if not isSkipTitle:
    st.header(script)
  #####
  d = runIGQCore(yrStart)
  st.header('Table')
  df = d['dfDict']['IGV']
  ql.stWriteDf(ul.merge(
    df['Close'].round(2), df['High'].round(2),
    (100 * d['r5S']).round(2).rename('5d%'),
    how='inner',
  ).tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

def runMTQCore(yrStart):
  # MTUM signal → long QQQ. WPR7<-80 & IBS<.2; exit C>H[-1] | IBS>.9 | TS7; vt .32 / max1.5
  # Seated @b 2026-11-11 as MTM; renamed MTQ 2026-11-19. IBS entry .3→.2 2026-11-11.
  und = 'QQQ'
  etc = ['MTUM']
  volTgt = .32
  maxWgt = 1.5
  dp, dw, dfDict, hv = ql.btSetup([und] + etc, yrStart=yrStart - 1)
  for und2 in etc:
    dp = dp.drop(und2, axis=1)
    dw = dw.drop(und2, axis=1)
    hv = hv.drop(und2, axis=1)
  #####
  df = dfDict['MTUM']
  wprS = ta.willr(df['High'], df['Low'], df['Close'], length=7)
  ibsS = ql.getIbsS(df)
  isEntryS = (wprS < -80) & (ibsS < .2)
  isExitS = (df['Close'] > df['High'].shift(1)) | (ibsS > .9)
  stateS = ql.getStateS_timestop(isEntryS, isExitS, 7, isCleaned=True, isMonthlyRebal=True)
  dw[und] = stateS
  dw = (dw * volTgt / hv).clip(0, maxWgt)
  d = dict()
  d['dp'] = dp
  d['dw'] = dw
  d['dfDict'] = dfDict
  d['wprS'] = wprS
  d['ibsS'] = ibsS
  return d

def runMTQ(yrStart, isSkipTitle=False):
  script = 'MTQ'
  if not isSkipTitle:
    st.header(script)
  #####
  d = runMTQCore(yrStart)
  st.header('Table')
  ql.stWriteDf(ul.merge(d['wprS'].rename('WPR7').round(1), d['ibsS'].rename('IBS').round(3), how='inner').tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

def runRSSCore(yrStart):
  und='SPY'
  dp, dw, dfDict, hv = ql.btSetup([und],yrStart=yrStart-1)
  #####
  cS = dfDict[und]['Close']
  vixS = ql.getIndxCloseS('VIX', cS, yrStart - 1)
  rsiS = ta.rsi(cS, length=2).rename('RSI2')
  ibsS = ql.getIbsS(dfDict[und],4)
  ratioS = (cS/cS.rolling(200).mean()).rename('Ratio')
  vixRatioS = (vixS.rolling(40).mean()/vixS.rolling(65).mean()).rename('VIX Ratio')
  #####
  isEntryS = (rsiS < 25) & (ibsS<.3) & (ratioS>1) & (vixRatioS<1)
  isExitS = (rsiS > 75) | (ibsS>.7) | (ratioS<=1) | (vixRatioS>=1)
  stateS = ql.getStateS(isEntryS, isExitS, isCleaned=True, isMonthlyRebal=True)
  #####
  # Summary
  dw[und] = stateS * 2
  #dw.loc[dw.index.year < yrStart] = 0
  d=dict()
  d['dp']=dp
  d['dw']=dw
  d['vixS']=vixS
  d['rsiS']=rsiS
  d['ibsS']=ibsS
  d['ratioS']=ratioS
  d['vixRatioS']=vixRatioS
  d['stateS']=stateS
  return d

def runRSS(yrStart,isSkipTitle=False):
  script = 'RSS'
  if not isSkipTitle:
    st.header(script)
  #####
  d=runRSSCore(yrStart)
  st.header('Table')
  tableS = ul.merge(d['dp'],d['rsiS'].round(1),d['ibsS'].round(3),d['ratioS'].round(3),d['vixS'],d['vixRatioS'].round(3), d['stateS'].ffill(), how='inner')
  ql.stWriteDf(tableS.tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

def runWMRCore(yrStart):
  # Weekly sparse MR (WMR): SPY week<-2% at NYSE week-end → next-open;
  # skip iff isBW_short & isBW_long (dual backwardation). Else ON.
  # isBW_short: VIX9D>=VIX (missing VIX9D → True = require ~isBW_long).
  # isBW_long:  VIX>=VIX3M (missing VIX3M → True).
  # Consec ON stay + weekly VT rebal; no ME. VT 0.32 / maxWgt 1.5.
  # Week-end: history = last bar in W-FRI on the tape; tip = NYSE calendar.
  # 2026-12-15 base (was VIX<VIX3M only): @8+2.00 vs +1.59; n52; DD14.7.
  und = 'SPY'
  volTgt, maxWgt, thr = .32, 1.5, -.02
  dp, dw, dfDict, hv = ql.btSetup([und], yrStart=yrStart - 1)
  #####
  df = dfDict[und]
  oS, cS = df['Open'], df['Close']
  vixS = ql.getIndxCloseS('VIX', cS, yrStart - 1)
  vix9DS = ql.getIndxCloseS('VIX9D', cS, yrStart - 1)
  vix3MS = ql.getIndxCloseS('VIX3M', cS, yrStart - 1)
  # Missing leg → treat as BW so dual-skip falls back to the other leg (pre-2011 ≡ isBW_long only).
  isBW_shortS = (vix9DS.isna() | (vix9DS >= vixS)).rename('isBW_short')
  isBW_longS = (vix3MS.isna() | (vixS >= vix3MS)).rename('isBW_long')
  weekRetS = cS[ql.getIsNyseWeekEndS(cS.index)].pct_change().rename('WeekRet')
  isDualBWS = (isBW_shortS & isBW_longS).reindex(weekRetS.index).fillna(True)
  stateS = ((weekRetS < thr) & ~isDualBWS).astype(float)
  #####
  dw[und] = stateS
  dw = (dw * volTgt / hv).clip(0, maxWgt)
  dw.loc[dw.index.year < yrStart] = np.nan  # no warmup-yr stamps (else 2007 cal row)
  dp[und] = oS.shift(-1)  # tip = NA until next session prints
  #####
  d = dict()
  d['dp'] = dp
  d['dw'] = dw
  d['df'] = df
  d['vixS'] = vixS
  d['vix9DS'] = vix9DS
  d['vix3MS'] = vix3MS
  d['isBW_shortS'] = isBW_shortS
  d['isBW_longS'] = isBW_longS
  d['weekRetS'] = weekRetS
  return d

def runWMR(yrStart, isSkipTitle=False):
  script = 'WMR'
  if not isSkipTitle:
    st.header(script)
  #####
  d = runWMRCore(yrStart)
  st.header('Table')
  we = d['weekRetS'].index[d['weekRetS'].index.year >= yrStart]
  tableS = ul.merge(
    d['df']['Close'].reindex(we).round(2),
    d['dp'].iloc[:, 0].reindex(we).round(2).rename('Next Open'),
    d['vix9DS'].reindex(we).round(2),
    d['vixS'].reindex(we).round(2),
    d['vix3MS'].reindex(we).round(2),
    d['isBW_shortS'].reindex(we).astype(int),
    d['isBW_longS'].reindex(we).astype(int),
    d['weekRetS'].reindex(we).round(4),
    how='inner')
  ql.stWriteDf(tableS.tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  # ql.bt needs finite tip prices; table keeps honest NA on Next Open
  dpBt = d['dp'].copy()
  if dpBt.iloc[-1].isna().any():
    dpBt.iloc[-1] = dpBt.iloc[-2]
  ql.bt(script, dpBt, d['dw'], yrStart)

def runYPSCore(yrStart):
  # XLY/XLP 1d ratio thrust > 1.75 x sd60 -> long SPY (ES) same close; TS5
  # VT 0.29 / maxWgt 1.5 — ql.bt MDD 14.9% since 2017 (2020-03-16; .30 = 15.4%) (2026-11-11)
  # Seated @b 2026-11-12 (swap WRS→YPS; ART 83.3 Strong).
  und = 'SPY'
  etc = ['XLY', 'XLP']
  volTgt = .29
  maxWgt = 1.5
  dp, dw, dfDict, hv = ql.btSetup([und] + etc, yrStart=yrStart - 1)
  for und2 in etc:
    dp = dp.drop(und2, axis=1)
    dw = dw.drop(und2, axis=1)
    hv = hv.drop(und2, axis=1)
  #####
  yS = dfDict['XLY']['Close']
  pS = dfDict['XLP']['Close']
  relS = (np.log(yS).diff() - np.log(pS).diff()).rename('Rel')
  thrS = (1.75 * relS.rolling(60).std().shift(1)).rename('Thr')
  chgS = (yS / pS).pct_change().rename('XLY/XLP 1D')
  isEntryS = chgS > thrS
  isExitS = isEntryS & False
  stateS = ql.getStateS_timestop(isEntryS, isExitS, 5, isCleaned=True, isMonthlyRebal=True)
  dw[und] = stateS
  dw = (dw * volTgt / hv).clip(0, maxWgt)
  d = dict()
  d['dp'] = dp
  d['dw'] = dw
  d['chgS'] = chgS
  d['thrS'] = thrS
  return d

def runYPS(yrStart, isSkipTitle=False):
  script = 'YPS'
  if not isSkipTitle:
    st.header(script)
  #####
  d = runYPSCore(yrStart)
  st.header('Table')
  ql.stWriteDf(ul.merge(d['chgS'].round(3), d['thrS'].round(3), how='inner').tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

#####
# Other MRs
#####
def runCOS3Core(yrStart):
  # SMH Ret1D<-2% ∩ ratio>1 ∩ ¬Fri → SOXL close→next open.
  # Fixed size 1/3 (3× und ≈ 1× notionally). ¬Fri aligned with COS/COS2. Seated @b.
  # Dict mirrors COS (+ ret1S, ratioS). Signal SMH; trade SOXL.
  und, size = 'SOXL', 1 / 3
  etc = ['SMH']
  _, _, dfDict, _ = ql.btSetup([und] + etc, yrStart=yrStart - 1)
  #####
  soxlDf = dfDict[und]
  smhDf = dfDict['SMH']
  oS, cS = soxlDf['Open'], soxlDf['Close']
  ret1S = ql.applyDates(smhDf['Close'].pct_change(), cS).rename('SMH Ret 1D')
  ratioS = ql.applyDates(
    smhDf['Close'] / smhDf['Close'].rolling(200).mean(), cS).rename('Ratio')
  stateS = (
    (ret1S < -0.02) & (ratioS > 1) & (soxlDf.index.dayofweek != 4)
  ).fillna(False).rename('State')
  df = ul.merge(
    ql.applyDates(smhDf['Close'], cS).rename('SMH Close'),
    oS.rename('SOXL Open'),
    cS.rename('SOXL Close'),
    how='inner')
  #####
  dp, dw, px, dwI = ql.getOnCloseNextOpen(und, oS, cS, stateS, size, 'COS3', yrStart)
  #####
  d = dict()
  d['dp'] = dp
  d['dw'] = dw
  d['dpIntraday'] = px
  d['dwIntraday'] = dwI
  d['df'] = df
  d['ret1S'] = ret1S
  d['ratioS'] = ratioS
  d['stateS'] = stateS.astype(float)
  return d

def runCOS3(yrStart, isSkipTitle=False):
  script = 'COS3'
  if not isSkipTitle:
    st.header(script)
  #####
  d = runCOS3Core(yrStart)
  st.header('Table')
  tableS = ul.merge(
    d['df']['SMH Close'].round(2),
    d['df']['SOXL Open'].round(2),
    d['df']['SOXL Close'].round(2),
    d['ret1S'].round(3), d['ratioS'].round(3), d['stateS'], how='inner')
  ql.stWriteDf(tableS.tail())
  st.header('Weights')
  ql.dwTail(d['dwIntraday'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

def runHMRCore(yrStart):
  # 2828.HK: IBS<0.15 & IBS2<0.4 & WPR14<-70; exit IBS>0.50 or 4d; VT 0.32 / maxWgt 1
  # IBS thr .20→.15 2026-12-02 (QuantP 10–20 warn ablation; stand UPI↑ DD↓; Alpha flat).
  # (vs fixed-1: 2017 nearly flat; 2008 DD 32.6%→18.9%). Prior 0.36/1.5 sat on 1.5 cap.
  und = '2828.HK'
  volTgt = .32
  maxWgt = 1.0
  dp, dw, dfDict, hv = ql.btSetup([und], yrStart=yrStart - 1)
  df = dfDict[und]
  ibsS = ql.getIbsS(df)
  ibs2S = ql.getIbsS(df, n=2).rename('IBS2')
  wprS = ta.willr(df['High'], df['Low'], df['Close'], length=14).rename('WPR')
  isEntryS = (ibsS < .15) & (ibs2S < .4) & (wprS < -70)
  isExitS = ibsS > .50
  stateS = ql.getStateS_timestop(isEntryS, isExitS, 4, isCleaned=True, isMonthlyRebal=True)
  dw[und] = stateS
  dw = (dw * volTgt / hv).clip(0, maxWgt)
  d = dict()
  d['dp'] = dp
  d['dw'] = dw
  d['dfDict'] = dfDict
  d['ibsS'] = ibsS
  d['ibs2S'] = ibs2S
  d['wprS'] = wprS
  return d

def runHMR(yrStart, isSkipTitle=False):
  script = 'HMR'
  if not isSkipTitle:
    st.header(script)
  d = runHMRCore(yrStart)
  st.header('Table')
  df = d['dfDict']['2828.HK']
  df2 = ul.merge(df['Close'].round(2), d['ibsS'].round(3), d['ibs2S'].round(3), d['wprS'].round(1), how='inner')
  ql.stWriteDf(df2.tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

def runJMRCore(yrStart):
  # EWJ/−FXY: DXJ IBS<.15 ∩ EWJ IBS<.3; exit DXJ IBS>.7 | TS7; VT 0.32 / maxWgt 1 on EWJ
  # (was fixed ±1 — HV usually <0.32 so clip binds; align with HMR size)
  volTgt = .32
  maxWgt = 1.0
  etc=['DXJ']
  dp, dw, dfDict, hv = ql.btSetup(ul.spl('EWJ,FXY')+etc,yrStart=yrStart-1)
  dp2 = dp.copy()
  for und2 in etc:
    dp = dp.drop(und2, axis=1)
    dw = dw.drop(und2, axis=1)
    hv = hv.drop(und2, axis=1)
  #####
  # Align DXJ→EWJ calendar (DXJ can miss a US session → timestop len mismatch).
  ibs_EWJ = ql.getIbsS(dfDict['EWJ']).rename('IBS EWJ')
  ibs_DXJ = ql.getIbsS(dfDict['DXJ']).reindex(ibs_EWJ.index).rename('IBS DXJ')
  isEntryS = (ibs_DXJ < .15) & (ibs_EWJ < .3)
  isExitS = ibs_DXJ > .7
  stateS = ql.getStateS_timestop(isEntryS, isExitS, 7, isCleaned=True, isMonthlyRebal=True)
  #####
  dw['EWJ'] = stateS
  dw['EWJ'] = (dw['EWJ'] * volTgt / hv['EWJ']).clip(0, maxWgt)
  dw['FXY'] = -dw['EWJ']
  #####
  d=dict()
  d['dp']=dp
  d['dp2']=dp2
  d['dw']=dw
  d['dfDict']=dfDict
  d['ibs_DXJ']=ibs_DXJ
  d['ibs_EWJ']=ibs_EWJ
  return d

def runJMR(yrStart,isSkipTitle=False):
  script = 'JMR'
  if not isSkipTitle:
    st.header(script)
  #####
  d=runJMRCore(yrStart)
  st.header('Table')
  df2 = ul.merge(d['dp2'],d['ibs_DXJ'].round(3), d['ibs_EWJ'].round(3), how='inner')
  ql.stWriteDf(df2.tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

def runKMRCore(yrStart):
  # 069500.KO (KODEX 200): IBS<0.05; exit IBS>0.8; no hib; TS4; VT 0.32 / maxWgt 1
  # Reseat @b 2026-12-02 (house-hold redraw; prior e.1×.5|hib TS5 VT.32 DD20.9 FAIL).
  # VT .22→.32 2026-12-02: Harness O+VT dial (VT=32% ∩ MDD<15%; was .22 / MDD6.1% FAIL).
  # Express live via KOSPI200 futures (KRW); Alpha tape = ETF.
  und = '069500.KO'
  volTgt = .32
  maxWgt = 1.0
  dp, dw, dfDict, hv = ql.btSetup([und], yrStart=yrStart - 1)
  df = dfDict[und]
  ibsS = ql.getIbsS(df)
  isEntryS = ibsS < .05
  isExitS = ibsS > .8
  stateS = ql.getStateS_timestop(isEntryS, isExitS, 4, isCleaned=True, isMonthlyRebal=True)
  dw[und] = stateS
  dw = (dw * volTgt / hv).clip(0, maxWgt)
  d = dict()
  d['dp'] = dp
  d['dw'] = dw
  d['dfDict'] = dfDict
  d['ibsS'] = ibsS
  return d

def runKMR(yrStart, isSkipTitle=False):
  script = 'KMR'
  if not isSkipTitle:
    st.header(script)
  d = runKMRCore(yrStart)
  st.header('Table')
  df = d['dfDict']['069500.KO']
  df2 = ul.merge(df['Close'].round(2), d['ibsS'].round(3), how='inner')
  ql.stWriteDf(df2.tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

#####
# Hedges
#####
def runSCI(yrStart,isSkipTitle=False):
  script = 'SCI'
  if not isSkipTitle:
    st.header(script)
  ######
  dp, dw, dfDict, hv = ql.btSetup(ul.spl('IEI,REM,GLD,GDXJ,XLE,OIH'),yrStart=yrStart-1)
  idx = dw.index[ql.endpoints(dp)]
  dw.loc[idx, 'IEI'] = 0.8
  dw.loc[idx, 'REM'] = -0.4
  dw.loc[idx, 'GLD'] = 0.6
  dw.loc[idx, 'GDXJ'] = -0.2
  dw.loc[idx, 'XLE'] = 0.6
  dw.loc[idx, 'OIH'] = -0.4
  st.header('Prices')
  ql.stWriteDf(dp.tail())
  st.header('Weights')
  ql.dwTail(dw)
  ql.bt(script, dp, dw, yrStart)


def runVCACore(yrStart):
  und='VIXM'
  etc=ul.spl('SPY')
  dp, dw, dfDict, _ = ql.btSetup([und]+etc,yrStart=yrStart-1)
  spyS = (dfDict['SPY']['Close']).rename('SPY')
  for und2 in etc:
    dp = dp.drop(und2, axis=1)
    dw = dw.drop(und2, axis=1)
  #####
  spyRatioS = (spyS / spyS.rolling(200).mean()).rename('SPY Ratio')
  ibsS = ql.getIbsS(dfDict['SPY'])
  #####
  vixS = ql.getIndxCloseS('VIX', spyS, yrStart - 1)
  vixRatioS = (vixS / vixS.rolling(10).mean()).rename('VIX Ratio')
  hvS = (spyS.pct_change().rolling(10).std() * math.sqrt(252) * 100).rename('HV')
  eVRPS= (vixS-hvS).rename('eVRPS')
  eVRPS_pctl = eVRPS.rolling(252).rank(pct=True).rename('eVRPS Pctl')
  #####
  m= lambda s: ql.applyDates(s,dw).ffill().fillna(0)
  w1 = m((spyRatioS < 1) & (ibsS > 0.75) & (vixRatioS > 1))
  w2 = m((eVRPS_pctl <= 0.25) & (vixRatioS > 1))
  dw[und] = ql.cleanS((w1 + w2).clip(upper=1), isMonthlyRebal=False)
  dw=ql.cleanS(dw,isMonthlyRebal=True)
  #####
  d=dict()
  d['dp']=dp
  d['dw']=dw
  d['SPY'] = spyS
  d['spyRatioS'] = spyRatioS
  d['ibsS'] = ibsS
  d['VIX'] = vixS
  d['vixRatioS'] = vixRatioS
  d['hvS']=hvS
  d['eVRPS'] = eVRPS
  d['eVRPS_pctl'] = eVRPS_pctl
  return d

def runVCA(yrStart,isSkipTitle=False):
  script = 'VCA'
  if not isSkipTitle:
    st.header(script)
  #####
  d=runVCACore(yrStart)
  st.header('Tables')
  tableS = ul.merge(d['dp'], d['SPY'], d['spyRatioS'].round(3), d['ibsS'].round(3),
                    d['VIX'], d['vixRatioS'].round(3), d['hvS'].round(2), d['eVRPS'].round(2), (d['eVRPS_pctl'] * 100).round(1), how='inner')
  ql.stWriteDf(tableS.tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

def runVCA2Core(yrStart):
  und='VIXY'
  etc=ul.spl('SPY')
  dp, dw, dfDict, _ = ql.btSetup([und]+etc,yrStart=yrStart-1)
  spyS = (dfDict['SPY']['Close']).rename('SPY')
  for und2 in etc:
    dp = dp.drop(und2, axis=1)
    dw = dw.drop(und2, axis=1)
  #####
  vix1DS = ql.getIndxCloseS('VIX1D', spyS, yrStart - 1)
  sma3S = vix1DS.rolling(3).mean().rename('VIX1D SMA3')
  isAthS = (spyS == spyS.rolling(252).max()).rename('SPY ATH?')*1
  #####
  isEntryS = (sma3S <= 10) & (isAthS == 1)
  isExitS = sma3S > 12
  dw[und] = ql.getStateS(isEntryS, isExitS, isCleaned=True, isMonthlyRebal=True)
  #####
  d=dict()
  d['dp']=dp
  d['dw']=dw
  d['vix1DS'] = vix1DS
  d['spyS'] = spyS
  d['sma3S'] = sma3S
  d['isAthS'] = isAthS
  return d

def runVCA2(yrStart,isSkipTitle=False):
  script = 'VCA2'
  if not isSkipTitle:
    st.header(script)
  #####
  d=runVCA2Core(yrStart)
  st.header('Tables')
  tableS = ul.merge(d['dp'], d['vix1DS'].round(2), d['sma3S'].round(2),
                    d['spyS'],d['isAthS'].astype(int), how='inner')
  ql.stWriteDf(tableS.tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

#####
# VCA3 — gold ATH ∩ VIX9D SMA3≤14 (Lab 2026-11-01); seated @b
# ATH ∩ GLD↑ ∩ GLD/SMA50>1 ∩ VIX9D SMA3≤14 → VIXY hold1d
#####
def runVCA3Core(yrStart):
  und='VIXY'
  etc=ul.spl('SPY,GLD')
  dp, dw, dfDict, _ = ql.btSetup([und]+etc,yrStart=yrStart-1)
  spyS = (dfDict['SPY']['Close']).rename('SPY')
  gldS = (dfDict['GLD']['Close']).rename('GLD')
  for und2 in etc:
    dp = dp.drop(und2, axis=1)
    dw = dw.drop(und2, axis=1)
  #####
  isAthS = (spyS == spyS.rolling(252).max()).rename('SPY ATH?')*1
  isGLDUpS = (gldS.pct_change() > 0).rename('GLD↑?')*1
  ratioS = (gldS / gldS.rolling(50).mean()).rename('Ratio')
  vix9DS = ql.getIndxCloseS('VIX9D', spyS, yrStart - 1)
  sma3S = vix9DS.rolling(3).mean().rename('VIX9D SMA3')
  #####
  dw[und] = ql.cleanS(
    ((isAthS == 1) & (isGLDUpS == 1) & (ratioS > 1) & (sma3S <= 14))*1,
    isMonthlyRebal=True,
  )
  #####
  d=dict()
  d['dp']=dp
  d['dw']=dw
  d['spyS']=spyS
  d['gldS']=gldS
  d['isAthS']=isAthS
  d['isGLDUpS']=isGLDUpS
  d['ratioS']=ratioS
  d['vix9DS']=vix9DS
  d['sma3S']=sma3S
  return d

def runVCA3(yrStart,isSkipTitle=False):
  script = 'VCA3'
  if not isSkipTitle:
    st.header(script)
  #####
  d=runVCA3Core(yrStart)
  st.header('Tables')
  tableS = ul.merge(d['dp'], d['spyS'], d['gldS'].round(2),
                    d['isAthS'].astype(int), d['isGLDUpS'].astype(int),
                    d['ratioS'].round(3), d['vix9DS'].round(2),
                    d['sma3S'].round(2), how='inner')
  ql.stWriteDf(tableS.tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

#####
# VCA4 — SPY↑ ∩ VVIX day-chg>2% ∩ VVIX/SMA20>1 → VIXY (Lab 2026-11-18)
# Fear-on-rally / vol-of-vol; @b with BCS a→b. Ex-SVH rename.
#####
def runVCA4Core(yrStart):
  und = 'VIXY'
  etc = ul.spl('SPY')
  dp, dw, dfDict, _ = ql.btSetup([und] + etc, yrStart=yrStart - 1)
  spyS = (dfDict['SPY']['Close']).rename('SPY')
  for und2 in etc:
    dp = dp.drop(und2, axis=1)
    dw = dw.drop(und2, axis=1)
  #####
  vvixS = ql.getIndxCloseS('VVIX', spyS, yrStart - 1)
  vvixChgS = vvixS.pct_change().rename('VVIX Chg%')
  ratioS = (vvixS / vvixS.rolling(20).mean()).rename('Ratio')
  #####
  dw[und] = ql.cleanS(
    ((spyS.pct_change() > 0) & (vvixChgS > .02) & (ratioS > 1)) * 1,
    isMonthlyRebal=True,
  )
  #####
  d = dict()
  d['dp'] = dp
  d['dw'] = dw
  d['spyS'] = spyS
  d['vvixS'] = vvixS
  d['vvixChgS'] = vvixChgS
  d['ratioS'] = ratioS
  return d

def runVCA4(yrStart, isSkipTitle=False):
  script = 'VCA4'
  if not isSkipTitle:
    st.header(script)
  #####
  d = runVCA4Core(yrStart)
  st.header('Tables')
  tableS = ul.merge(
    d['dp'], d['spyS'], d['vvixS'].round(2), d['vvixChgS'].round(3),
    d['ratioS'].round(3), how='inner')
  ql.stWriteDf(tableS.tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

#####
# VCA5 — SPY 3↑ ∩ Ratio250<1 ∩ Ratio5>1 → VIXY; exit Ratio5<1 | TS9; ME clean
#####
def runVCA5Core(yrStart):
  und = 'VIXY'
  etc = ul.spl('SPY')
  dp, dw, dfDict, _ = ql.btSetup([und] + etc, yrStart=yrStart - 2)
  spyDf = dfDict['SPY']
  spyS = spyDf['Close'].rename('SPY')
  for und2 in etc:
    dp = dp.drop(und2, axis=1)
    dw = dw.drop(und2, axis=1)
  #####
  hS, lS, cS = spyDf['High'], spyDf['Low'], spyDf['Close']
  ratio5S = (cS / cS.rolling(5).mean()).rename('Ratio 5D')
  ratio250S = (cS / cS.rolling(250).mean()).rename('Ratio 250D')
  isUp3S = (
    (hS > hS.shift(1)) & (hS.shift(1) > hS.shift(2)) & (hS.shift(2) > hS.shift(3))
    & (lS > lS.shift(1)) & (lS.shift(1) > lS.shift(2)) & (lS.shift(2) > lS.shift(3))
  )
  #####
  dw[und] = ql.cleanS(
    ql.applyDates(
      ql.getStateS_timestop(
        isUp3S & (ratio250S < 1) & (ratio5S > 1), ratio5S < 1, 9,
        isCleaned=False, isMonthlyRebal=False,
      ).fillna(0) > 0, dw) * 1.0,
    isMonthlyRebal=True,
  )
  #####
  d = dict()
  d['dp'] = dp
  d['dw'] = dw
  d['spyS'] = spyS
  d['ratio5S'] = ratio5S
  d['ratio250S'] = ratio250S
  return d

def runVCA5(yrStart, isSkipTitle=False):
  script = 'VCA5'
  if not isSkipTitle:
    st.header(script)
  #####
  d = runVCA5Core(yrStart)
  st.header('Tables')
  tableS = ul.merge(
    d['dp'], d['spyS'], d['ratio250S'].round(3), d['ratio5S'].round(3), how='inner')
  ql.stWriteDf(tableS.tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

#####
# Cryptos
#####
def runBCSCore(yrStart):
  # BTC trend: >50DMA & >0.8x240d high; monthly; VT 0.20 / maxWgt 1 (tier-2 und; Harness 2026-11-18)
  # Renamed BTS→BCS 2026-11-15. Alt1→Etc 2026-12-11; Cryptos section 2026-12-17.
  volTgt = .20
  maxWgt = 1.0
  cS = pl.getPriceHistoryCrypto('BTC', yrStart=yrStart)['Close']
  ratioS = (cS / cS.rolling(50).mean()).rename('Ratio')
  ratio2S = (cS / cS.rolling(240).max()).rename('Ratio2')
  dw = ((ratioS > 1) & (ratio2S > 0.8)).rename('BTC').to_frame()
  dp = cS.rename('BTC').to_frame()
  hv = ql.getHV(dp, af=365)
  dw = ql.cleanS(dw, isMonthlyRebal=True)
  dw = (dw * volTgt / hv).clip(0, maxWgt)
  d = dict()
  d['dp'] = dp
  d['dw'] = dw
  d['ratioS'] = ratioS
  d['ratio2S'] = ratio2S
  return d

def runBCS(yrStart, isSkipTitle=False):
  script = 'BCS'
  if not isSkipTitle:
    st.header(script)
  d = runBCSCore(yrStart)
  st.header('Table')
  tableS = ul.merge(d['dp'], d['ratioS'].round(3), d['ratio2S'].round(3), how='inner')
  ql.stWriteDf(tableS.tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

def runETSCore(yrStart):
  # ETH MAMA L/S (TV Hilbert): cross → SC; stop-on-close 2×ATR14; VT / maxWgt 1; af365.
  # Seated @b 2026-12-17 (variant A dig; name reused — was BNO Donch shelf).
  # cleanS(state) monthly then VT (house); weights stamp on flips + ME only.
  # VT 0.1 for now (was VT*0.103 MDD15 2017+ af365).
  volTgt = .105
  maxWgt = 1.0
  atrK, warm = 2.0, 50
  und = 'ETH'
  df = pl.getPriceHistoryCrypto(und, yrStart=yrStart - 1)
  hS, lS, cS = df['High'], df['Low'], df['Close'].rename(und)
  dp = cS.to_frame()
  hv = ql.getHV(dp, af=365)
  medS = (hS + lS) / 2.0
  mamaDf = ta.mama(medS, fastlimit=0.5, slowlimit=0.05)
  ratioS = (mamaDf.iloc[:, 0] / mamaDf.iloc[:, 1]).rename('Ratio')
  isCrossUpS = (ratioS > 1) & (ratioS.shift(1) <= 1)
  isCrossDnS = (ratioS < 1) & (ratioS.shift(1) >= 1)
  isCrossUpS.iloc[:warm] = False
  isCrossDnS.iloc[:warm] = False
  atrS = ta.atr(hS, lS, cS, length=14)
  # Cross events only; stop path between events is vectorized on the Series slice.
  # (Full ffill-only state can't do stop-then-same-bar reverse.)
  stateS = pd.Series(0.0, index=df.index, name='State')
  stopS = pd.Series(np.nan, index=df.index, name='Stop')
  side = 0
  stop = np.nan
  prev = None
  def mFill(isOnS, side, stop):
    stateS.loc[isOnS] = side
    stopS.loc[isOnS] = stop
  for dt in df.index[isCrossUpS | isCrossDnS]:
    if side != 0 and prev is not None:
      pathS = (df.index > prev) & (df.index <= dt)
      hitS = (lS.loc[pathS] <= stop) if side == 1 else (hS.loc[pathS] >= stop)
      if hitS.any():
        j = hitS[hitS].index[0]
        mFill((df.index > prev) & (df.index < j), side, stop)
        side = 0
        stop = np.nan
      else:
        mFill((df.index > prev) & (df.index < dt), side, stop)
    a = atrS.loc[dt]
    a = 0.0 if pd.isna(a) else float(a)
    if bool(isCrossUpS.loc[dt]) and side != 1:
      side = 1
      stop = float(cS.loc[dt]) - atrK * a
    elif bool(isCrossDnS.loc[dt]) and side != -1:
      side = -1
      stop = float(cS.loc[dt]) + atrK * a
    stateS.loc[dt] = side
    stopS.loc[dt] = stop if side != 0 else np.nan
    prev = dt
  if side != 0 and prev is not None and prev < df.index[-1]:
    pathS = df.index > prev
    hitS = (lS.loc[pathS] <= stop) if side == 1 else (hS.loc[pathS] >= stop)
    if hitS.any():
      j = hitS[hitS].index[0]
      mFill((df.index > prev) & (df.index < j), side, stop)
    else:
      mFill(pathS, side, stop)
  dw = stateS.rename(und).to_frame()
  dw = ql.cleanS(dw, isMonthlyRebal=True)
  dw = dw * (volTgt / hv).clip(0, maxWgt)
  d = dict()
  d['dp'] = dp
  d['dw'] = dw
  d['df'] = df
  d['ratioS'] = ratioS
  d['stopS'] = stopS
  d['stateS'] = stateS
  return d

def runETS(yrStart, isSkipTitle=False):
  script = 'ETS'
  if not isSkipTitle:
    st.header(script)
  d = runETSCore(yrStart)
  st.header('Table')
  # H/L needed to see stop-touch exits (Low≤stop long / High≥stop short → C same)
  ql.stWriteDf(ul.merge(
    d['df'][['Close', 'High', 'Low']].round(2),
    d['ratioS'].round(3),
    d['stopS'].round(2),
    d['stateS'].astype(int),
    how='inner',
  ).tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

#####
# Etc
#####
# AHS — Investlab https://investlab.substack.com/p/adaptive-hedge-a-cheaper-way-to-survive
#        Carlson   https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5334772
#        ICOM.LSE listed 2017-07-26; PriceLib switches from DJP splice on 2018-10-31
def runAHSCore(yrStart):
  # 2026-10-21: drop SH only; keep GLD; VT raised to size-limits MDD edge (<15%)
  # 2026-11-18: month-flat when isGLDNearHHV63S (TAA GLD-booth cousin abrasion)
  volTgt, maxWgt = .18, 1.5
  unds = ul.spl('TLT,ICOM.LSE,GLD,UUP')
  lbs = (3, 6, 12)
  dp, dw, dfDict, hv = ql.btSetup(unds, yrStart=yrStart - 1)
  #####
  meIdx = dp.index.to_series().groupby(dp.index.to_period('M')).max()
  me = dp.loc[meIdx]
  scoreS = sum(me.pct_change(k) for k in lbs) / len(lbs)
  nposS = sum((me.pct_change(k) > 0) * 1 for k in lbs)
  ratioS = dp / dp.rolling(200).mean()
  isGLDNearHHV63S = ql.applyDatesBoolean(ql.getIsGLDNearHHV63S(dfDict['GLD'], thr=.98), dw) * 1.0
  #####
  held = []
  for dt in me.index:
    sc = scoreS.loc[dt]
    if sc.isna().any():
      continue
    if float(isGLDNearHHV63S.loc[dt]) > 0:
      dw.loc[dt] = 0.0
      held = []
      continue
    npos = nposS.loc[dt].where(ratioS.loc[dt] > 1, 0)
    ranked = sc.sort_values(ascending=False).index
    rank = pd.Series(range(1, len(ranked) + 1), index=ranked)
    nxt = [t for t in held if rank[t] <= 3 and npos[t] >= 2]
    for t in ranked:
      if t in nxt:
        continue
      if rank[t] <= 2 and npos[t] >= 2:
        nxt.append(t)
      if len(nxt) >= 2:
        break
    nxt = nxt[:2]
    held = nxt
    raw = pd.Series(0.0, index=unds)
    raw[nxt] = .5
    dw.loc[dt] = (raw * volTgt / hv.loc[dt]).clip(0, maxWgt)
  #####
  d = dict()
  d['dp'] = dp
  d['dw'] = dw
  d['ratioS'] = ratioS
  d['isGLDNearHHV63S'] = isGLDNearHHV63S
  return d

def runAHS(yrStart, isSkipTitle=False):
  script = 'AHS'
  if not isSkipTitle:
    st.header(script)
  d = runAHSCore(yrStart)
  st.header('Prices')
  ql.stWriteDf(d['dp'].tail())
  st.header('Table')
  ql.stWriteDf(ul.merge(
    d['ratioS'].round(3), d['isGLDNearHHV63S'], how='inner').tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

def runGEOCore(yrStart):
  volTgt = .32
  #####
  wDict = {'NATO.LSE': .5, 'NUCL.LSE': .5}
  unds = list(wDict.keys())
  etc = ul.spl('ITA,U-UN.TO')
  dp, dw, dfDict, hv = ql.btSetup(unds + etc, yrStart=yrStart - 1)
  dp2 = dp.copy()
  for und2 in etc:
    dp = dp.drop(und2, axis=1)
    dw = dw.drop(und2, axis=1)
    hv = hv.drop(und2, axis=1)
  #####
  # NATO.LSE signal
  itaS = dfDict['ITA']['Close']
  itaMS = itaS.iloc[ql.endpoints(itaS)]
  ratio12S_ITA = (itaMS / itaMS.rolling(12).mean()).rename('ITA Ratio 12M')
  dw['NATO.LSE'] = ql.applyDates(ratio12S_ITA > 1, dw)
  #####
  # NUCL.LSE signal
  uunS = dfDict['U-UN.TO']['Close']
  uunMS = uunS.iloc[ql.endpoints(uunS)]
  rocS_UUN = uunMS.ffill().pct_change(fill_method=None).rename('UUN ROC 1M')
  dw['NUCL.LSE'] = ql.applyDates(rocS_UUN > 0, dw)
  #####
  dw = ql.cleanS(dw, isMonthlyRebal=True)
  dw = dw * (volTgt / hv).clip(0, 1)
  for und in unds:
    dw[und] *= wDict[und]
  #####
  d = dict()
  d['dp'] = dp
  d['dp2'] = dp2
  d['dw'] = dw
  d['ratio12S_ITA'] = ratio12S_ITA
  d['rocS_UUN'] = rocS_UUN
  return d

def runGEO(yrStart, isSkipTitle=False):
  script = 'GEO'
  if not isSkipTitle:
    st.header(script)
  #####
  d = runGEOCore(yrStart)
  st.header('Table')
  ql.stWriteDf(ul.merge(d['dp2'], d['ratio12S_ITA'].round(3), d['rocS_UUN'].round(3), how='inner').tail())
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

def runZBTCore(yrStart):
  # Carson / Detrick official ZBT dates (table 25 Apr 2025)
  # 2026-11-19: VT0.32 / maxWgt1.5 (Simon; dig preferred fixed2 — confidence cut).
  zbtDates = [
    '2009-03-18','2011-10-14','2013-10-08','2015-10-08','2019-01-07','2023-03-31',
    '2023-11-03','2025-04-25',
  ]
  und = 'QQQ'
  volTgt = .32
  maxWgt = 1.5
  dp, dw, dfDict, hv = ql.btSetup([und],yrStart=yrStart-1)
  #####
  eom = ql.getNYSEEomS(dp.index).fillna(0) == 1
  sigM = pd.to_datetime(zbtDates).to_period('M')
  m = dp.index.to_period('M')
  isEntryS = eom & m.isin(sigM)
  isExitS = eom & m.isin(sigM + 3) & ~isEntryS
  dw[und] = ql.getStateS(isEntryS, isExitS, isCleaned=True, isMonthlyRebal=True)
  dw = (dw * volTgt / hv).clip(0, maxWgt)
  d=dict()
  d['dp']=dp
  d['dw']=dw
  return d

def runZBT(yrStart,isSkipTitle=False):
  script = 'ZBT'
  if not isSkipTitle:
    st.header(script)
  #####
  d=runZBTCore(yrStart)
  st.header('Prices')
  ql.dwTail(d['dp'])
  st.header('Weights')
  ql.dwTail(d['dw'])
  ql.bt(script, d['dp'], d['dw'], yrStart)

#####


#####

def runAggregate(yrStart,strategies,weights,script,isBFill=False, isCorrs=False):
  st.header(script)
  #####
  # Weights
  st.header('Weights')
  z = zip(strategies, weights)
  df = pd.DataFrame(z, columns=ul.spl('Strategy,Weight')).set_index('Strategy')
  ql.stWriteDf(df)
  #####
  # Calcs
  dp = pd.DataFrame()
  for strategy in strategies:
    dp[strategy] = ul.cachePersist('r', strategy)
  dp = ql.applyDates(dp, dp.iloc[:,-1]).ffill()
  if isBFill: dp=dp.bfill()
  dw = dp * np.nan
  pe = ql.endpoints(dw)
  for i in range(len(weights)):
    dw.iloc[pe, i] = weights[i]
  #####
  # Backtest
  ql.bt(script, dp, dw, yrStart)
  #####
  # Corrs
  if isCorrs:
    st.header('Corrs')
    ql.stWriteDf(dp.pct_change().corr().round(3))
  #####
  # Recent performance
  st.header('Recent Performance')
  dp2 = dp.copy()
  dp2[script] = ul.cachePersist('r', script)
  dp2 = dp2[[script] + strategies]
  dp2 = (dp2 / dp2.iloc[-1]).tail(23) * 100
  dp2 = dp2.round(2)
  ql.stWriteDf(dp2, isMaxHeight=True)
