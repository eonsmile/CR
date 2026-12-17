###############
# Price Library
###############
import UtilLib as ul
from UtilLib import SHARED_DICT
import streamlit as st
import numpy as np
import pandas as pd
import requests
import pendulum
import re
import yahooquery
import curl_cffi
import warnings
import os
import random
import time


def _cryptoDayCacheKey(und, yrStart):
  # Two stamps per HKT day: pre805 (00:00–08:04) and day (from 08:05).
  # First miss in a window hits CC once; further calls reuse CACHE_DIR until the other window / next day.
  d = pendulum.now('Asia/Hong_Kong').format('YYYYMMDD')
  win = 'day' if _isCryptoPost805() else 'pre805'
  return f"ccHist_{und}_{int(yrStart)}_{d}_{win}"

def _isCryptoPost805():
  # Cutover 08:05 Asia/Hong_Kong — fresh histoday once after this, else pre-805 window.
  now = pendulum.now('Asia/Hong_Kong')
  return now.hour * 60 + now.minute >= 8 * 60 + 5

def _trimCryptoPreList(df):
  # Floor 2010-7-16 (BTC earliest useful tape); then drop zero/neg Close before first real print.
  if df is None or len(df) == 0 or 'Close' not in df.columns:
    return df
  df = df.loc[df.index > pd.Timestamp('2010-7-16')]
  if len(df) == 0:
    return df
  ok = df['Close'].astype(float) > 0
  if not ok.any():
    return df
  return df.loc[df.index >= df.index[ok.argmax()]].copy()

def getPriceHistory(und, yrStart=SHARED_DICT['yrStart']):
  dtStart=str(yrStart)+ '-1-1'
  if und.endswith('.T') or und.endswith('.TO'):
    df = getPriceHistoryYahoo(und, yrStart=yrStart)
    df = df.loc[df.index >= pd.Timestamp(dtStart)]
  else:
    ticker=und
    if '.' not in ticker:
      ticker=f"{und}.US"
    df=pd.DataFrame(requests.get(f"https://eodhd.com/api/eod/{ticker}?api_token={st.secrets['eodhd_api_key']}&fmt=json&from={dtStart}").json())
    df['date'] = pd.to_datetime(df['date'])
    df['ratio'] = df['adjusted_close'] / df['close']
    for field in ul.spl('open,high,low'):
      df[f"adjusted_{field}"] = df[field] * df['ratio']
    df = df[ul.spl('date,adjusted_open,adjusted_high,adjusted_low,adjusted_close,volume')]
    #####
    df = df.set_index('date')
    df.columns = ul.spl('Open,High,Low,Close,Volume')
    df = df.sort_values(by=['date']).round(10)
  #####
  def m(df,fn,sub=''):
    df2 = pd.read_csv(f"Data/{sub}{fn}", index_col=0, parse_dates=True, date_format='%m/%d/%Y')
    for col in ['Open', 'High', 'Low', 'Volume']:
      df2[col] = df2['Close'] * (0 if col == 'Volume' else 1)
    return ul.extend(df, df2)

  # Decommissioned Archive patchovers moved 2026-11-18 → Lab/data/Archive/
  # (CSVs + PriceLib_decommissioned.py). Live CSV patchovers only below.

  if und in ul.spl('GDXJ,NATO.LSE,NUCL.LSE,ICOM.LSE'):
    if und=='GDXJ':
      dtStart='2009-11-30'
    elif und == 'NATO.LSE':
      dtStart = '2023-7-31'
    elif und == 'NUCL.LSE':
      dtStart = '2023-2-28'
    elif und == 'ICOM.LSE':
      # Listed 2017-07-26; live tape is sparse until 2018. Switchover 2018-10-31.
      dtStart = '2018-10-31'
    else:
      dtStart = None
    if dtStart is not None: df = df.loc[df.index >= dtStart]
    df = m(df, f"{und}.csv")
  elif und=='VIX1D.INDX':
    dtStart = '2023-4-24'
    df = df.loc[df.index>=dtStart]
  elif und == '2828.HK':
    df = rtPatch2828(df)
  return df

def getPriceHistoryCrypto(und, yrStart=SHARED_DICT['yrStart']):
  # CryptoCompare histoday for fsym=und (BTC, ETH, …): at most one API load per
  # und+yrStart per window — pre-08:05 HKT, then again after 08:05 for that HKT day.
  # Key rolls with date; same CACHE_DIR persist as other PriceLib feeds.
  cacheKey = _cryptoDayCacheKey(und, yrStart)
  hit = ul.cachePersist('r', cacheKey, expireMins=36 * 60)
  if hit is not None:
    return _trimCryptoPreList(hit)
  keys = [k for k in ul.spl(os.getenv('CC_API_KEYS', '')) if k]
  if not keys:
    raise RuntimeError('cryptocompare histoday: CC_API_KEYS empty')
  random.shuffle(keys)
  data = None
  # ConnectionReset / timeout / rate-limit: rotate key + retry.
  for attempt in range(max(3, len(keys))):
    key = keys[attempt % len(keys)]
    z = f"https://min-api.cryptocompare.com/data/v2/histoday?fsym={und}&tsym=USD&allData=true&api_key={key}"
    try:
      j = requests.get(z, timeout=30).json()
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
      time.sleep(1.5)
      continue
    data = j.get('Data')
    if j.get('Response') == 'Success' and isinstance(data, dict) and data.get('Data'):
      break
    data = None
    time.sleep(0.5)
  else:
    # CC dead — Yahoo last resort so AR/TAA don't crash on 10054 / rate-limit.
    df = getPriceHistoryYahoo(f'{und}-USD', yrStart=yrStart)
    df = _trimCryptoPreList(df)
    ul.cachePersist('w', cacheKey, df)
    return df
  df = pd.DataFrame(data['Data'])
  df['date'] = [pendulum.from_timestamp(s).naive() for s in df['time']]
  df['open'] = df['close'].shift()
  df = df[['date', 'open', 'high', 'low', 'close', 'volumefrom']]
  df = df.set_index('date')
  df.columns = ul.spl('Open,High,Low,Close,Volume')
  df = df.sort_values(by=['date']).round(10)
  df = _trimCryptoPreList(df)
  ul.cachePersist('w', cacheKey, df)
  return df

def getPriceHistoryFred(id, yrStart=SHARED_DICT['yrStart']):
  dtStart = f"{yrStart}-01-01"
  url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={id}&cosd={dtStart}"
  df = pd.read_csv(url, parse_dates=['observation_date'], index_col='observation_date')
  df.columns = [id]
  df = df.replace('.', np.nan).astype(float).dropna()
  df.index.name = None
  return df[id]

def getPriceHistoryNaver(und):
  """Recent daily OHLC from Naver Finance (Korea). `und` = 6-digit code or *.KO ticker."""
  code = re.match(r'^(\d{6})', str(und).strip()).group(1)
  now = pendulum.now('Asia/Seoul')
  url = (
    f"https://api.finance.naver.com/siseJson.naver"
    f"?symbol={code}&requestType=1&startTime={now.subtract(days=10).format('YYYYMMDD')}"
    f"&endTime={now.format('YYYYMMDD')}&timeframe=day"
  )
  with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    r = curl_cffi.Session(impersonate="chrome").get(
      url,
      headers={'Referer': f'https://finance.naver.com/item/main.naver?code={code}'},
      timeout=15,
    )
  rows = re.findall(
    r'\[\s*"(\d{8})"\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)',
    r.text,
  )
  df = pd.DataFrame(rows, columns=['date', 'Open', 'High', 'Low', 'Close'])
  df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')
  df = df.set_index('date')
  for c in ul.spl('Open,High,Low,Close'):
    df[c] = df[c].astype(float)
  df['Volume'] = 0
  return df.sort_index()

def getPriceHistoryYahoo(und, yrStart=SHARED_DICT['yrStart']):
  dtStart = str(yrStart) + '-1-1'
  period = max(2, pendulum.now().year - yrStart + 1)
  with warnings.catch_warnings():
    warnings.simplefilter('ignore', category=FutureWarning)
    session = curl_cffi.Session(impersonate="chrome")
    df = yahooquery.Ticker(und, session=session).history(period=f"{period}y")
  df.index = df.index.droplevel('symbol')
  df.index = pd.DatetimeIndex(pd.to_datetime(
    [pendulum.parse(str(x)).date() for x in df.index]
  )).tz_localize(None).normalize()
  df.index.name = 'date'
  ratio = df['adjclose'] / df['close']
  df['open'] = df['open'] * ratio
  df['high'] = df['high'] * ratio
  df['low'] = df['low'] * ratio
  df['close'] = df['adjclose']
  df = df[['open', 'high', 'low', 'close', 'volume']]
  df.columns = ul.spl('Open,High,Low,Close,Volume')
  df = df.sort_index().round(10)
  df = df[~df.index.duplicated(keep='last')]
  df = df.loc[df.index >= pd.Timestamp(dtStart)]
  return df

def rtPatch2828(df, und='2828.HK'):
  """Same-day bar for 2828 after HK close (wall ≥16:29 HKT).

  EODHD EOD is often still on T-1 at this time. Prefer EODHD real-time only when its
  stamp is CAS-final (≥16:08 HKT). Otherwise use our own feed (Yahoo) for today.
  """
  now = pendulum.now('Asia/Hong_Kong')
  if now.hour * 60 + now.minute < 16 * 60 + 29:
    return df
  today = now.date()
  if df is None or len(df) == 0 or df.index.max().date() >= today:
    return df

  row = None
  # 1) EODHD real-time — only if timestamp looks like post-CAS final (≥16:08)
  try:
    q = requests.get(
      f"https://eodhd.com/api/real-time/{und}?api_token={st.secrets['eodhd_api_key']}&fmt=json",
      timeout=20).json()
    qHkt = pendulum.from_timestamp(int(q['timestamp']), tz='UTC').in_timezone('Asia/Hong_Kong')
    if qHkt.date() == today and qHkt.hour * 60 + qHkt.minute >= 16 * 60 + 8:
      row = {k: float(q[k.lower()]) for k in ul.spl('Open,High,Low,Close')}
      vol = q.get('volume')
      row['Volume'] = 0 if vol in (None, 'NA') else float(vol)
  except Exception:
    row = None

  # 2) Own feed — Yahoo today's bar when EODHD is not final (typical ~16:29)
  if row is None:
    try:
      y = getPriceHistoryYahoo(und, yrStart=max(2000, today.year - 1))
      y = y.loc[y.index.normalize() == pd.Timestamp(today)]
      if len(y):
        r = y.iloc[-1]
        row = {k: float(r[k]) for k in ul.spl('Open,High,Low,Close,Volume')}
    except Exception:
      row = None

  if row is None:
    return df
  df = pd.concat([df, pd.DataFrame([row], index=[pd.Timestamp(today)])])
  return df[~df.index.duplicated(keep='last')].sort_index()
