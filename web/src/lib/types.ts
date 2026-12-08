/** Shapes returned by the FastAPI service (api/main.py, ta_payload.py). */

export type StockRef = { t: string; n: string; ex?: string };

/** 🧭 风险雷达 — see risk_radar.py. 利空 = "down", 利好 = "up". */
export type RiskEvidence = {
  eid: string;
  d: string;
  source: string;
  kind: "filing" | "data" | "qa" | "macro" | "research" | "news";
  title: string;
  url: string | null;
  risk: string;
  dir: "down" | "up";
  strength: number;
  fact: boolean;
  note: string | null;
  tagged_by: "rule" | "ai";
  weight: number;
};

export type RiskLevel = "高" | "中" | "低";
export type RiskTier = "高" | "偏高" | "中" | "偏低" | "低" | "证据不足";

export type RiskRow = {
  id: string;
  kind: "macro" | "micro";
  name: string;
  en: string;
  exposure: RiskLevel;
  exposure_source: "measured" | "ai" | "default";
  exposure_note: string;
  down: number;
  up: number;
  n: number;
  tier: RiskTier;
  lean: "偏空" | "偏多" | "中性";
  d7_down: number;
  d7_up: number;
  trend: { down: number[]; up: number[] };
  bear: string | null;
  bull: string | null;
  watch: string[];
  evidence: RiskEvidence[];
};

export type RiskSourceStatus = {
  source: string; label: string; ok: boolean; n: number; reason: string | null; secs?: number;
};

export type RiskReading = {
  key: string; label: string; risk: string; rate: boolean;
  beta: number; t: number; r2: number; weeks: number; level: RiskLevel;
};

export type RiskRadar = {
  symbol: string;
  name: string;
  market: "CN" | "US" | "CA";
  as_of: string;
  refreshed_at: string | null;
  synthesized_at: string | null;
  persisted: boolean;
  summary: {
    down: number | null;
    up: number | null;
    down_tier: RiskTier;
    up_tier: RiskTier;
    top: { id: string; name: string; down: number; exposure: RiskLevel; d7_down: number } | null;
    n: number;
    facts: number;
    opinions: number;
    stored: number;
    untagged: number;
    irrelevant: number;
  };
  sources: RiskSourceStatus[];
  readings: RiskReading[];
  risks: RiskRow[];
  method: {
    window_days: number; min_evidence: number; opinion_weight: number; scale_k: number;
    half_life: Record<string, number>; credibility: Record<string, number>;
  };
};
export type HistoryRef = StockRef & { at?: string | null };

export type Num = number | null;

export type Header = {
  date: string;
  close: Num;
  prev_close: Num;
  change_pct: Num;
  total_mv_yi: Num;
  circ_mv_yi: Num;
  /** Raw, in the instrument's own currency. Format by market, not by 亿. */
  market_cap: Num;
  pe_ttm: Num;
  pb: Num;
  turnover_rate: Num;
  /** Parabolic SAR on the last bar. Absent from an API older than the field. */
  sar?: {
    value: Num; trend: "long" | "short";
    /** How far price can move against the trend before the stop is hit, %. */
    distance_pct: Num;
    since: string; bars: number;
  } | null;
};

export type ActiveBox = {
  kind: "BOX" | "RISING_CHANNEL" | "FALLING_CHANNEL";
  status: string;
  status_cn: string;
  top?: Num;
  bot?: Num;
  height_pct?: Num;
  position?: Num;
  touches_top?: number;
  touches_bot?: number;
  sessions?: number;
  quality?: Num;
  drift_pct?: Num;
  r2?: Num;
};

export type Signals = {
  squeeze: boolean;
  accumulation: boolean;
  bull: string[];
  bear: string[];
  box: ActiveBox | null;
  regime: string;
  adx: Num;
  adx_pattern: string;
};

export type ChartBox = {
  from: number;
  to: number;
  kind: string;
  status_cn: string;
  is_active: boolean;
  top?: Num;
  bot?: Num;
  zone?: Num;
  touches_top?: number;
  touches_bot?: number;
  height_pct?: Num;
  sessions?: number;
  quality?: Num;
  drift_pct?: Num;
  r2?: Num;
};

export type Segment = { from: number; to: number };
export type RegimeSegment = Segment & { regime: string; color: string };

export type SeriesKey =
  | "MA5" | "MA10" | "MA20" | "MA50" | "MA60" | "MA200" | "EMA5"
  | "BB_Upper" | "BB_Lower"
  | "Vol_Scaled_OBV" | "OBV_Mom"
  | "MACD" | "MACD_Signal" | "MACD_Hist"
  | "RSI" | "RSI_P10" | "RSI_P90"
  | "ADX" | "ADX_LOWESS" | "ADX_BB_Upper" | "ADX_BB_Lower" | "DI_Plus" | "DI_Minus"
  | "Price_Z" | "Volume_Z"
  | "PE_TTM"
  | "MF_Daily" | "MF_Rolling"
  | "SAR" | "SAR_Trend";

export type Chips = {
  /** Price of each histogram bin, low → high. */
  prices: number[];
  /** Percent of the float held at that price. Same length as `prices`. */
  weights: number[];
  winner_rate: Num;
  trapped_rate: Num;
  weight_avg: Num;
  concentration: Num;
  cost_5pct: Num;
  cost_15pct: Num;
  cost_50pct: Num;
  cost_85pct: Num;
  cost_95pct: Num;
  peak_price: Num;
  n_peaks: number;
  peaks: { price: Num; share: Num }[];
  setup_score: Num;
  setup_label: string | null;
  converged: boolean;
  seed_remaining: Num;
  cum_turnover_pct: Num;
  sessions: number;
  decay: number;
};

export type MarketCode = "CN" | "US" | "CA";

export type Analysis = {
  ticker: string;
  name: string;
  market: MarketCode;
  currency: string;
  currency_symbol: string;
  /** Red means UP in Shanghai and DOWN in New York. Never assume. */
  up_is_red: boolean;
  benchmark_name: string;
  sector: string | null;
  header: Header;
  signals: Signals;
  boxes: ChartBox[];
  dates: string[];
  ohlcv: { o: Num[]; h: Num[]; l: Num[]; c: Num[]; v: Num[] };
  series: Record<SeriesKey, Num[]>;
  markers: {
    price: Record<
      | "accumulation" | "squeeze" | "squeeze_bull" | "squeeze_bear"
      | "downtrend_reversal" | "uptrend_reversal" | "exit_macd"
      | "screaming_buy" | "screaming_sell",
      number[]
    >;
    macd: Record<"trigger" | "peaking" | "bearish_cross", number[]>;
    rsi: Record<"bottoming" | "peaking", number[]>;
    adx: Record<
      | "di_screaming_buy" | "di_screaming_sell"
      | "bottoming" | "reversing_up" | "peaking" | "reversing_down",
      number[]
    >;
    z: Record<"oversold" | "overbought", number[]>;
  };
  adx_ribbon: { i: number; state: string; color: string }[];
  bands: {
    regime: RegimeSegment[];
    macd_uptrend: Segment[];
    macd_downtrend: Segment[];
  };
  chips: Chips | null;
  has_moneyflow: boolean;
  initial_visible: number;
};

/** POST /simulate/{ticker} — the hypothetical next bar and its indicators. */
export type SimResult = {
  date: string;
  ohlcv: { o: Num; h: Num; l: Num; c: Num; v: Num };
  ohl_supplied: boolean;
  series: Partial<Record<SeriesKey, Num>>;
  signals: Record<string, boolean | string>;
  adx_pattern: string | null;
  conditions_met: number;
};

/** GET /compare/{ticker}?with= — a second stock, in both scalings. */
export type CompareResult = {
  ticker: string;
  name: string;
  price: Num[];
  rebased: Num[];
  change_pct: Num;
};

/** POST /whatif-ai/{ticker} — 尾盘推演. */
export type WhatIfAi = {
  mode: "ghost" | "actual";
  bar_date: string;
  /** Served from the cache rather than freshly generated. */
  cached?: boolean;
  /** When the cached read was made. Absent on a fresh one. */
  generated_at?: string | null;
  /**
   * How formed the bar was. Null for a ghost bar, which is complete by
   * construction. `complete: false` means the volume figures in the read are
   * projections from a part-finished session.
   */
  session?: {
    market: string;
    complete: boolean;
    elapsed_pct: number;
    local_time: string;
    projectable: boolean;
  } | null;
  crossings: { what: string; dir: "up" | "down"; detail: string }[];
  read: {
    headline?: string;
    bar_read?: string;
    key_changes?: string[];
    bull_case?: string;
    bear_case?: string;
    stance?: { call?: string; conviction?: string; why?: string; if_holding?: string; if_flat?: string };
    levels?: { confirm?: string; invalidate?: string; note?: string };
    next_session_plan?: string;
    what_would_change_my_mind?: string[];
    caveats?: string[];
  };
};

/** GET /sectors/{ticker}?window= — 板块相关性 + 板块轮动. */
export type SectorRow = {
  name: string;
  color: string;
  /** 沪深300, drawn apart from the sectors: it is the market, not a theme. */
  benchmark: boolean;
  /** The stock is a constituent of this sector index. */
  member: boolean;
  /** One of the five highest-affinity sectors — drawn in colour. */
  top: boolean;
  /** Correlation in the most recent window. */
  r: Num;
  /** Mean correlation across the window shown. */
  mean_r: Num;
  series: Num[];
};

export type SectorAnalysis = {
  window: number;
  dates: string[];
  sectors: SectorRow[];
  /** Leading sector per bar, run-length encoded. */
  dominant: { from: number; to: number; sector: string }[];
  summary: {
    top: string;
    top_r: Num;
    top_is_member: boolean;
    /** Heavy constituent tracking its own index — r near 1 is arithmetic. */
    self_index: boolean;
    trend: "strengthening" | "weakening" | "stable";
    r5: Num;
    r20: Num;
    rotations: number;
    verdict: "high" | "moderate" | "low";
    leaders: { sector: string; days: number; pct: number }[];
    n_leaders: number;
    sessions: number;
  };
};

/** GET /compare-stats/{ticker}?with=&window= — 量化对比. */
export type Valuation = {
  pe_start: Num; pe_end: Num;
  pb_start: Num; pb_end: Num;
  mv_yi: Num;
  turnover_avg_pct: Num;
  /** Change in the multiple, and in implied trailing EPS. These COMPOUND. */
  rerating_pct: Num;
  earnings_pct: Num;
  priced_from: string;
};

export type StockProfile = {
  label: string;
  total_return_pct: Num;
  cagr_pct: Num;
  vol_annual_pct: Num;
  sharpe: Num;
  max_drawdown_pct: Num;
  best_day_pct: Num;
  worst_day_pct: Num;
  positive_days_pct: Num;
  bars: number;
  beta?: Num;
  alpha_annual_pct?: Num;
  r2?: Num;
  up_capture_pct?: Num;
  down_capture_pct?: Num;
  valuation: Valuation | null;
};

export type PairStats = {
  window: string;
  market: MarketCode | null;
  bars: number;
  from: string;
  to: string;
  benchmark: { label: string; total_return_pct: Num } | null;
  a: StockProfile;
  b: StockProfile;
  pair: {
    correlation: Num;
    beta_a_on_b: Num;
    r2: Num;
    return_gap_pct: Num;
    tracking_error_pct: Num;
    information_ratio: Num;
    ratio: Num[];
    dates: string[];
    monthly: { month: string; rel_pct: Num }[];
  };
  attribution: {
    market_return_pct: Num;
    gap_pct: Num;
    /** A's growth divided by B's. beta_factor × alpha_factor equals this. */
    gap_ratio: Num;
    beta_factor_pct: Num;
    alpha_factor_pct: Num;
    /** Zero by construction — kept as proof the split is exact. */
    residual_pct: Num;
    beta_a: Num; beta_b: Num;
    alpha_a_pct: Num; alpha_b_pct: Num;
    years: Num;
  } | null;
};

/** GET /alerts — the nightly watchlist scan, reshaped for filtering. */
export type AlertSignal = {
  id: string;
  cn: string;
  en: string;
  group: string;
  dir: "bull" | "bear";
  /** Present on 箱体 signals: the numbers from the bracketed tag. */
  detail: {
    bot: number; top: number; position_pct: number;
    touches_top: number; touches_bot: number;
    quality: number; height_pct: number;
  } | null;
};

export type AlertChips = {
  setup_score: Num;
  setup_label: string | null;
  winner_rate: Num;
  concentration: Num;
  pct_from_peak: Num;
  n_peaks: number | null;
  peak_price: Num;
  converged: boolean | null;
};

export type AlertStock = {
  t: string; n: string;
  bias: string;
  price: Num; rsi: Num; adx: Num; macd: Num; volume: Num;
  signal_count: number;
  signals: AlertSignal[];
  sectors: string[];
  chips: AlertChips | null;
  chip_shape: string | null;
};

export type AlertFeed = {
  scan_date: string;
  age_days: number | null;
  stale: boolean;
  stocks: AlertStock[];
  facets: {
    signals: { id: string; cn: string; group: string; dir: "bull" | "bear"; count: number }[];
    sectors: { name: string; count: number }[];
    bias: { id: string; count: number }[];
    shapes: { name: string; count: number }[];
  };
  groups: string[];
};

/** GET /basket?symbols=&window= — 多股对比. */
export type BasketStock = StockProfile & {
  symbol: string;
  /** Mean correlation to the OTHER members, never to itself. */
  corr_to_peers: Num;
  /** Growth relative to the equal-weight basket: 1.2 = 20% ahead of it. */
  vs_basket: Num;
  rank_return: number;
  rank_alpha?: number;
};

export type BasketVerdict = {
  symbol: string | null;
  kind: "warn" | "weak" | "ok" | "mixed";
  text: string;
};

export type BasketStats = {
  window: string;
  market: MarketCode | null;
  bars: number;
  from: string;
  to: string;
  benchmark: { label: string; total_return_pct: Num } | null;
  basket: {
    total_return_pct: Num;
    avg_correlation: Num;
    /** False when "they move together" is not true of this group. */
    cohesive: boolean;
    spread_pct: Num;
  };
  stocks: BasketStock[];
  symbols: string[];
  correlation: Num[][];
  verdicts: BasketVerdict[];
};

/** GET/POST /strategies/{name} — the watchlist screens. */
export type StrategyRow = {
  ticker: string;
  name: string;
  verdict?: string;
  verdict_cn: string;
  rank?: number;
  why?: string;
  /** 做T */
  score?: Num;
  range_pct?: Num;
  turnover_pct?: Num;
  meanrev_bias?: Num;
  adx?: Num;
  range_pos?: Num;
  limit_event?: boolean;
  parts?: Record<string, Num>;
  /** 反转 */
  rules?: Record<string, boolean | null>;
  passed?: number;
  z?: Num;
  rsi?: Num;
  down_days?: Num;
  vol_exhausted?: boolean;
  limit_down_streak?: number;
  vs_sector_pp?: Num;
  ret_5d_pct?: Num;
};

export type StrategyResult = {
  scanned_at: string | null;
  age_hours: Num;
  stale: boolean;
  count: number;
  counts: Record<string, number>;
  rows: StrategyRow[];
};

/** POST /strategies/pair-trade — 配对交易. */
/** How the two legs actually came back together — see pair_trade.leg_pattern. */
export type LegPattern = "BOTH_UP" | "BOTH_DOWN" | "A_UP_B_DOWN" | "B_UP_A_DOWN" | "FLAT";

export type PairTrade = {
  entry: string; exit: string;
  entry_z: number; exit_z: number;
  direction: "BUY_A" | "BUY_B";
  open: boolean;
  buy_code: string; buy_name: string;
  entry_price: Num; exit_price: Num; pnl_pct: Num;
  /** Each leg over the window. pnl_pct is whichever of these we bought. */
  a_ret_pct: Num; b_ret_pct: Num;
  pattern: LegPattern | null;
};

export type PairResult = {
  code_a: string; code_b: string; name_a: string; name_b: string;
  eg_p: number; adf_p: number; hurst: number; corr: number;
  half_life: number; beta_now: number; z_now: number; score: number;
  coint_ok: boolean; adf_ok: boolean; hurst_ok: boolean; hl_ok: boolean;
  signal: "BUY_A" | "BUY_B" | "WATCH" | "NEUTRAL";
  signal_cn: string; buy: string; reduce: string;
  buy_name: string; reduce_name: string;
  /** Shared x-axis: dates, the z-score, and both legs' closes are aligned. */
  dates: string[]; z_series: Num[]; px_a: number[]; px_b: number[];
  trades: PairTrade[];
  closed: number; win_rate: Num; avg_pnl_pct: Num;
};

/**
 * The thresholds the engine actually applied, shipped from the module that
 * applies them (pair_trade.GATES) so the on-screen help cannot drift from
 * the rules it describes.
 */
export type PairGates = {
  coint_p: number; adf_p: number;
  hurst_max: number; hl_min: number; hl_max: number;
  entry_z: number; watch_z: number;
  good_score: number; max_score: number;
  z_window: number; ols_window: number;
};

export type PairTradeResult = {
  from: string; to: string; bars: number;
  z_window: number; ols_window: number;
  gates: PairGates;
  codes: StockRef[];
  pairs: PairResult[];
  skipped: { code_a: string; code_b: string;
             name_a: string; name_b: string; why: string }[];
};

/**
 * POST /strategies/lead-lag-history — same-direction follow-through.
 *
 * Every number in σ of the FOLLOWER's own trailing volatility, and every
 * response sign-aligned to the leader's move: positive always means "went
 * the same way", whether the pair rose together or fell together.
 */
export type FollowEvent = {
  date: string;
  /** The leader's move that day, in percent and in its own sigma. */
  a_ret: number; a_z: number;
  dir: "up" | "down";
  /** Follower's move at lag 0..maxlag, sign-aligned, in its own sigma. */
  resp: (number | null)[];
  /** Running total of resp from lag 1. */
  cum: (number | null)[];
  b_ret: (number | null)[];
};

export type FollowThrough = {
  a: string; b: string; name_a: string; name_b: string;
  lookback_days: number; window: number; threshold: number; maxlag: number;
  /** Sigma the follower must clear, same direction, to count as following. */
  follow: number;
  from: string; to: string; sessions: number;
  lags: { lag: number; n: number; mean: Num; median: Num; hit: Num; cum: Num }[];
  /** The same measurement with the pair slid out of alignment. */
  null: { lag: number; mean: number; mean_hi: number;
          hit: number; hit_hi: number; rotations: number }[];
  events: FollowEvent[];
  /** Null unless a lag cleared all three conditions — see rotation.verdict. */
  best_lag: number | null;
  margin: Num;
  /** Same-day response. Usually the whole story, and never a lead. */
  same_day: Num;
  enough: boolean;
};

/**
 * POST /portfolio/build — the ported mean-variance optimiser.
 *
 * `mode` is "max_sharpe" with no target, or "target" when a point on the
 * frontier was chosen: the least variance that reaches that return.
 */
export type BuildMode = "max_sharpe" | "min_variance" | "risk_parity" | "equal" | "target";

export type PortfolioBuild = {
  market: string;
  mode: BuildMode;
  mode_label: string;
  target_return_pct: number | null;
  max_weight_pct: number;
  rf_pct: number;
  lookback: number; duration: number;
  from: string; to: string;
  missing: string[];
  /** True when a chosen window of history replaced the lookback. */
  window: boolean;
  /** The stock whose late listing moved the window's start, if one did. */
  limited_by: { t: string; n: string; from: string } | null;
  holdings: { t: string; n: string; weight_pct: number;
              /** Share of portfolio volatility this position carries. */
              risk_pct: number;
              /** This stock alone over the same days. */
              solo: { ann_return_pct: Num; ann_vol_pct: Num; sharpe: Num;
                      max_drawdown_pct: Num } }[];
  /** Only in risk-parity mode: how close to equal the shares actually came. */
  parity: { equal_pct: Num; max_pct: Num; min_pct: Num;
            spread_pp: Num; reached: boolean } | null;
  /** Where the other strategies land, for comparison on the same axes. */
  marks: { mode: BuildMode; label: string; ret_pct: number;
           vol_pct: number; sharpe: Num }[];
  /** From the annualised moments, so the dot sits on the frontier. */
  opt: { ann_return_pct: number; ann_vol_pct: number; sharpe: number };
  stats: { ann_return_pct: Num; ann_vol_pct: Num; sharpe: Num;
           max_drawdown_pct: Num };
  equal_stats: { ann_return_pct: Num; ann_vol_pct: Num; sharpe: Num;
                 max_drawdown_pct: Num };
  risk: {
    enb: number; div_ratio: number;
    var_95_pct: number; var_99_pct: number;
    cvar_95_pct: number; cvar_99_pct: number;
    tail_95: number; tail_99: number;
    worst_day_pct: number; avg_worst5_pct: number;
  };
  assessment: {
    score: number; max: number; verdict: string;
    tone: "good" | "warn" | "bad"; summary: string;
    strengths: string[]; notes: string[]; warnings: string[];
  };
  /** `target` is fed back to re-solve at that point. */
  frontier: { vol_pct: number; ret_pct: number; target: number }[];
  /** Each stock alone — what the frontier is being compared against. */
  singles: { t: string; n: string; ret_pct: number; vol_pct: number }[];
  industries: IndustryExposure;
  correlation: { labels: string[]; rows: (number | null)[][] };
  dates: string[];
  curve: number[];
  equal_curve: number[];
  benchmark: { label: string; curve: (number | null)[] } | null;
};

/** Where the money is once tickers are collapsed into sectors. */
export type IndustryExposure = {
  rows: { t: string; n: string; industry: string; weight_pct: number }[];
  by_industry: { industry: string; weight_pct: number; count: number;
                 holdings: string[] }[];
  top_pct: number;
  tone: "good" | "warn" | "bad";
  note: string;
};

/** One up or down leg of an index. Hindsight: see `confirmed`. */
export type WindowRegime = {
  from: string; to: string;
  kind: "up" | "down";
  change_pct: number;
  sessions: number;
  /** The day the turn at the end of this leg could first have been known. */
  confirmed: string | null;
  open: boolean;
};

/** GET /portfolio/window/index */
export type PortfolioWindowIndex = {
  code: string; label: string;
  dates: string[]; closes: number[];
  regimes: WindowRegime[];
};

export type WindowStockStats = {
  from: string | null;
  days: number;
  /** Listed partway through the window, so it covers less of it. */
  partial: boolean;
  change_pct: Num;
  ann_return_pct: Num;
  ann_vol_pct: Num;
  sharpe: Num;
  max_drawdown_pct: Num;
  beta: Num;
};

/** POST /portfolio/window/stats */
export type PortfolioWindowStats = {
  from: string; to: string;
  sessions: number;
  missing: string[];
  index: WindowStockStats & { code: string; label: string };
  rows: (WindowStockStats & { t: string })[];
  /** Newest first; `cells[t][i]` is that stock's move over `regimes[i]`. */
  regimes: WindowRegime[];
  cells: Record<string, (number | null)[]>;
  /** Daily returns over the window; null where a pair shares too few days. */
  correlation: PortfolioBuild["correlation"];
};

/** POST /portfolio/window/industry — 行业轨迹, see industry_track.py. */
export type IndustryTrack = {
  symbol: string;
  market: string;
  freq: "W" | "D";
  /** Rolling span, in `unit`s: 26 周 or 60 日. */
  span: number;
  unit: string;
  market_proxy: { code: string; label: string };
  industries: { code: string; label: string }[];
  /** Asked for but did not load. */
  failed: string[];
  listed: string;
  /** Weight % if a constituent, false if known not to be, null if unknown (US: always). */
  member: Record<string, number | false | null>;
  /** With `series`: every array is on `dates`, the window index's sessions. */
  dates?: string[];
  close?: (number | null)[];
  raw?: Record<string, (number | null)[]>;
  ex?: Record<string, (number | null)[]>;
  market_raw?: (number | null)[];
  /** With start and end: daily returns inside the window. */
  window?: {
    from: string; to: string; days: number;
    market_raw: number | null;
    rows: Record<string, { raw: number | null; ex: number | null }>;
  };
};

/** POST /portfolio/simulate — decided weights, replayed further back. */
export type PortfolioSimulation = {
  from: string; to: string;
  asked_from: string | null;
  missing: string[];
  /** The stock whose late start cut the range short, if one did. */
  limited_by: { t: string; n: string; from: string } | null;
  dates: string[];
  curve: number[];
  mine_curve: number[] | null;
  /** One line per saved candidate, by its id. */
  candidates?: Record<string, number[]>;
  equal_curve: number[];
  benchmark: { label: string; curve: (number | null)[] } | null;
};

/** POST /portfolio/weigh — where a hand-set allocation lands. */
export type WeighResult = {
  market: string;
  sum_pct: number;
  /** Reported, never silently corrected. */
  balanced: boolean;
  ann_return_pct: number;
  ann_vol_pct: number;
  sharpe: Num;
  realised: { ann_return_pct: Num; ann_vol_pct: Num; sharpe: Num;
              max_drawdown_pct: Num };
  risk: PortfolioBuild["risk"];
  assessment: PortfolioBuild["assessment"];
  curve: number[];
  holdings: { t: string; n: string; weight_pct: number; risk_pct: number }[];
  industries: IndustryExposure;
  dates: string[];
};

/** One holding's drift, one point per recorded session. */
export type DriftSeries = {
  dates: string[];
  holdings: { t: string; n: string; drift_pp: (number | null)[] }[];
  alert_pp: number;
};

/** The five numbers the nightly rollup computes for a live fund. */
export type FundRisk = {
  days: number;
  ann_vol_pct: Num;
  beta_30d: Num;
  var_95_pct: Num;
  max_drawdown_pct: number;
  sharpe: Num;
};

/** GET /portfolio/funds — saved allocations. */
export type SavedFund = {
  id: number; name: string; benchmark: string | null;
  inception: string | null; created_at: string; holdings: number;
};

/** A fund's NAV history against its reference index. */
export type FundTracking = {
  valued: boolean;
  dates: string[];
  curve: number[];
  aum: Num;
  total_return_pct: Num;
  daily_return_pct: Num;
  alpha_pct: Num;
  inception_aum?: number;
  benchmark: { label: string; curve: (number | null)[] } | null;
};

export type FundDetail = {
  id: number; name: string; benchmark: string | null; inception: string | null;
  holdings: { t: string; n: string; weight_pct: number; since: string }[];
  tracking: FundTracking;
  /** Target weight against what the market has made it, latest session. */
  drift: { t: string; target_pct: number; actual_pct: number;
           drift_pct: number; as_of: string }[];
  /**
   * How the weights got there. Real and simulated are never mixed —
   * simulated is a retroactive "what this mandate would have done", and
   * putting it on the same line as measured history invents a track record.
   */
  drift_history: { real: DriftSeries | null; simulated: DriftSeries | null };
  risk: FundRisk | null;
  industries: IndustryExposure;
};

/**
 * GET /market/indices — the index strip above the heatmap.
 *
 * These markets close at different times, so every row carries its own date.
 * `behind_days` is against the newest row in the whole strip, not against
 * today; `today` means the bar belongs to the current date in that market's
 * timezone, i.e. the session may still be running.
 */
export type WorldIndex = {
  code: string;
  name: string;
  close: number;
  change_pct: number;
  date: string;
  spark: number[];
  behind_days?: number;
  today?: boolean;
};

export type WorldIndices = {
  groups: { name: string; tz: string; indices: WorldIndex[]; missing: number }[];
  as_of: string | null;
  fetched_at: string;
  total: number;
};

/**
 * GET /admin/sectors — sector membership, the input to every PPI.
 *
 * Admin-only, and the gate is on the server. The nav link is hidden for
 * everyone else as a convenience, not as the protection.
 */
export type AdminSector = {
  name: string;
  stocks: StockRef[];
  /** Soft-deleted rows, kept so a removal can be explained and undone. */
  removed: { t: string; n: string; removed_at: string }[];
};

export type AdminSectors = {
  sectors: AdminSector[];
  /** Below this a sector's index is one stock wearing a sector's name. */
  min_stocks: number;
  total_stocks: number;
};

/** POST /admin/sectors — created, or blocked on a manual Supabase step. */
export type NewSectorResult = {
  created: boolean;
  sector: string;
  stocks: string[];
  /** Run these in the Supabase SQL editor, then create again. */
  sql: string[];
  /** The rebuild started for the new sector, if one could be started. */
  job_id: string | null;
  /** Why it could not be — the sector still exists. */
  job_error: string | null;
};

/**
 * GET /admin/rebuild — PPI + breadth rebuilds.
 *
 * "stalled" is derived, not stored: a worker dies with its instance and
 * leaves the row saying "running" for good.
 */
export type RebuildJob = {
  job_id: string;
  job_type: string;
  scope: "all" | "some";
  sectors: string[];
  status: "pending" | "running" | "completed" | "failed" | "stalled";
  progress: number;
  message: string;
  error: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  age_minutes: number | null;
};

export type RebuildJobs = {
  jobs: RebuildJob[];
  /** True while any job is pending or running — the screen polls on this. */
  running: boolean;
  stale_minutes: number;
};

/** GET /equity/{ticker} — 个股研报. */
export type EquityPeriod = {
  period: string;
  revenue?: Num; operate_profit?: Num; net_profit?: Num;
  roe?: Num; roa?: Num; gross_margin?: Num; net_margin?: Num;
  debt_to_assets?: Num; current_ratio?: Num;
  revenue_yoy?: Num; profit_yoy?: Num; eps_yoy?: Num; ocf_to_revenue?: Num;
};

export type SegmentItem = {
  item: string; sales: Num; profit: Num; cost: Num;
  share_pct: Num; margin_pct: Num;
};

export type PeerRow = {
  /**
   * `name` is always the official stock_basic name for the code. The name
   * that was stored with the peer is kept in `claimed_name`, and a difference
   * is flagged rather than silently corrected — a rename is harmless, a code
   * that belongs to another company is how an AI-made list goes wrong.
   */
  ticker: string; name: string; is_target: boolean; why: string;
  claimed_name?: string | null;
  name_mismatch?: boolean;
  unknown_code?: boolean;
  pe_ttm: Num; pb: Num; mv_yi: Num; roe: Num;
  gross_margin: Num; net_margin: Num;
  revenue_yoy: Num; profit_yoy: Num; debt_to_assets: Num;
  period: string | null;
  ranks: Record<string, number>;
};

export type EquityBrief = {
  ticker: string; name: string; industry: string;
  fundamentals: { periods: EquityPeriod[] };
  filings: {
    forecast: Record<string, string | number | null>[];
    express: Record<string, string | number | null>[];
  };
  segments: {
    product: { period: string | null; items: SegmentItem[]; periods: string[] };
    region: { period: string | null; items: SegmentItem[]; periods: string[] };
  };
  /** products → macro sectors. Not nodes/edges. */
  supply_chain: {
    company_name?: string;
    products?: string[];
    macro_sectors?: string[];
    links?: { source: string; target: string }[];
  } | null;
  ai: {
    overview: Record<string, unknown> | null;
    porters: Record<string, unknown> | null;
    pestel: Record<string, unknown> | null;
    competitors: { competitors?: { ticker: string; name: string; why: string }[] } | null;
  };
  generated_at: Record<string, string | null>;
  missing: string[];
  /** The language the AI sections were asked for (lib/lang). */
  lang?: "zh" | "en";
  /** Sections shown in another language (an older English one) than asked for. */
  other_lang?: Record<string, string>;
  peers: { rows: PeerRow[]; n: number } | null;
};

/** GET/POST /alerts/notes — 明日预判. */
export type NoteClaim = {
  kind: string;
  label?: string;
  value?: number;
  value2?: number;
  lookback?: number;
  /** Filled in at resolution. null = nothing could decide it. */
  hit?: boolean | null;
  actual?: string;
  /** How often this claim would have been true anyway, in percent. */
  baseline?: number | null;
};

export type AlertNote = {
  id: number;
  ticker: string;
  scan_date: string;
  note: string;
  predictions: NoteClaim[];
  created_at: string;
  resolved_date: string | null;
  outcome: {
    bar: { date: string; open: number; high: number; low: number;
           close: number; volume: number; prev_close: number | null };
    claims: NoteClaim[];
    hits: number;
    decided: number;
    score_pct: Num;
    resolved?: string;
  } | null;
};

export type NoteScorecard = {
  rows: { kind: string; label: string; n: number; hits: number;
          rate_pct: number; baseline_pct: Num; edge_pp: Num }[];
  total: number;
  hits: number;
  rate_pct: Num;
  /** Below this many resolved claims the rates are noise. */
  meaningful_at: number;
};

// ── 市场看板 ────────────────────────────────────────────────────────────────

export type HeatStock = { t: string; n: string; mcap: number; pct: number };
export type HeatSector = { name: string; mcap: number; pct: number; stocks: HeatStock[] };
export type Heatmap = {
  trade_date: string;
  mcap: number;
  pct: number;
  /** False when the move fetch failed — every box grey for a reason. */
  has_moves: boolean;
  sectors: HeatSector[];
};

/**
 * The market_breadth table. NOT a member count, whatever the name says: each
 * cell is the sector index's own distance from its MA20, mapped from ±5% onto
 * 0–1 and clipped. See sector_rotation.load_trend.
 */
export type Breadth = {
  dates: string[];
  sectors: { name: string; latest: Num; values: Num[] }[];
  /** Sectors currently above their own 20-day mean. */
  hot: number;
  total: number;
};

export type IndexCompare = {
  indexes: { id: number; name: string; market: "CN" | "US"; method: string; live_from: string | null;
             dates: string[]; close: number[] }[];
};
export type IndexLive = {
  open: boolean; session: string | null; as_of: string | null; now: string; ttl: number;
  times?: string[];
  indexes: { id: number; name: string; ref_date?: string; ref_level?: number | null; level?: number | null;
             chg?: number | null; levels?: (number | null)[]; missing?: string[]; error?: string;
             /** Each held member's move so far today (%) and its contribution to the index (percentage points). */
             members?: Record<string, { chg: number | null; contrib: number | null }> }[];
};

// ── 信用与债务 ──────────────────────────────────────────────────────────────────
export type Weekly = { dates: string[]; v: Num[] };
export type CreditLevel = "calm" | "weak" | "stress";
export type CreditRecord = { n: number; median63: Num; up63: Num; dd63: Num; list: { date: string; r63: Num; dd63: Num }[] };
export type CreditBoard = {
  as_of: string; level: CreditLevel; level_label: string; level_since: string; hold: number; of: number;
  rules: { key: string; label: string; rule: string; ok: boolean | null; value: string | null; since: string | null }[];
  spreads: Record<string, Weekly & { label: string; now: Num; m6: Num; lo: Num; hi: Num }>;
  baa: Weekly & { bands: Record<"20" | "50" | "80", Num>; rank: Num };
  level_hist: Weekly;
  nfci: Weekly | null;
  sloos: Weekly | null;
  market: (Weekly & { key: string; name: string; price: Num; off_high: Num; m3: Num })[];
  record: { weak: CreditRecord; stress: CreditRecord; base: { median63: Num; up63: Num; dd63: Num } };
  us_debt: { now: Num; yoy: Num; asof: string } | null;
  credit_gdp: Record<"CN" | "US", Weekly | null>;
  china: Partial<Record<"tsf_yoy" | "m1_yoy" | "m2_yoy", Weekly | null>>;
};

// ── 杠杆周期 ──────────────────────────────────────────────────────────────────
export type CycleStage = "none" | "clearing" | "bottom" | "right";
export type CycleRule = { key: string; label: string; rule: string; ok: boolean | null; value: string | null; since: string | null };
export type CycleEpisodes = { n: number; median63: Num; up63: Num; median126: Num;
                              list: { date: string; r63: Num; r126: Num }[] };
export type LeverageCycle = {
  as_of: string;
  stage: CycleStage; stage_label: string; stage_since: string;
  layers: { key: string; title: string; items: CycleRule[]; hold: number; of: number }[];
  /** From 2014. `stage` is one letter a day: - c b r. */
  series: { dates: string[]; index: Num[]; balance: Num[]; ratio: Num[]; buy_share: Num[]; etf: Num[]; stage: string };
  bands: Record<"ratio" | "buy_share", Record<"10" | "20" | "50" | "80" | "90", Num>>;
  episodes: Record<"clearing" | "bottom" | "right", CycleEpisodes> & { base: { median63: Num; up63: Num; median126: Num } };
  latest: { balance: Num; ratio: Num; buy_share: Num; index: Num; repay: Num; buy: Num };
};

export type Leverage = {
  market: string;
  label: string;
  ok: boolean;
  unit: string;
  freq: string;
  latest: Num;
  prev: Num;
  asof: string | null;
  note: string | null;
  error: string | null;
  series: { period: string; value: Num }[];
  detail: { period: string; rzye?: Num; rqye?: Num;
            rzmre?: Num; rzche?: Num; net_fin?: Num }[];
};

export type TopList = {
  trade_date: string;
  rows: { t: string; n: string; close: Num; pct: Num;
          net: Num; net_rate: Num; reason: string }[];
};

export type WyckoffPhase = "accumulation" | "markup" | "distribution" | "markdown" | "transition";

export type Wyckoff = {
  name: string;
  phase: WyckoffPhase;
  phases: Record<string, { label: string; en: string; color: string; means: string }>;
  asof: string;
  since: string;
  days_in_phase: number;
  position_pct: number;
  volume_z: Num;
  volatility: number;
  vol_baseline: number;
  lookback: number;
  /** Bars a new phase must hold before it is reported. */
  confirm: number;
  dates: string[];
  bars: { o: number; h: number; l: number; c: number }[];
  channel: { high: number[]; low: number[] };
  spans: { from: number; to: number; phase: WyckoffPhase }[];
  edge: {
    horizon: number;
    baseline_pct: number;
    meaningful_at: number;
    overlapping: boolean;
    rows: { phase: WyckoffPhase; n: number; mean_pct: Num;
            edge_pp: Num; win_pct: Num; thin: boolean }[];
  };
};

export type Quadrant = "improving" | "leading" | "weakening" | "lagging";
export type RotationTrend = { now_pct: number; delta_pp: number };
export type RotationPoint = { date: string; ratio: number; mom: number };

export type RotationSector = {
  name: string;
  ratio: number;
  mom: number;
  quadrant: Quadrant;
  /** Sitting on the crossing point — the label is a coin flip. */
  neutral: boolean;
  distance: number;
  /** Compass bearing of the last leg, clockwise from north. */
  heading: Num;
  tail: RotationPoint[];
  /** Absolute trend: where the sector index sits against its own MA20. */
  trend: RotationTrend | null;
};

export type RotationCall = {
  name: string;
  ratio: number;
  mom: number;
  heading: Num;
  trend: RotationTrend | null;
  /** Whether the absolute trend moved the way the relative signal claims. */
  rising: boolean | null;
};

export type Rotation = {
  freq: "w" | "d";
  benchmark: string;
  asof: string;
  bars: number;
  dates: string[];
  params: { rs_window: number; mom_window: number; tail: number; horizon: number };
  quadrants: Record<Quadrant, { label: string; en: string; color: string; means: string }>;
  sectors: RotationSector[];
  calls: { into: RotationCall[]; outof: RotationCall[];
           leading: string[]; lagging: string[] };
  edge: {
    horizon: number;
    baseline_pct: number;
    rows: { quadrant: Quadrant; n: number; mean_pct: Num;
            edge_pp: Num; win_pct: Num }[];
  };
};

// ── MyQuestrade ─────────────────────────────────────────────────────────────

export type QtStatus = {
  connected: boolean;
  api_server?: string | null;
  connected_at?: string | null;
  access_expires_at?: string | null;
  /** Why the last refresh failed, if it did. Shown verbatim. */
  reason?: string | null;
  accounts?: QtAccountRef[];
};

export type QtAccountRef = {
  id: string; type: string; label: string;
  status: string; primary: boolean; client_type: string;
};

export type QtAccount = QtAccountRef & {
  positions: number;
  market_value_base: number;
  cash_base: number;
  per_currency: { currency: string; cash: number;
                  market_value: Num; total_equity: Num }[];
};

export type QtLot = {
  id: string; label: string; type: string;
  quantity: number;
  /** Per account, because ACB is per account — and a TFSA has none for tax. */
  avg_cost: Num;
  market_value: Num;
  market_value_base: Num;
  open_pnl: Num;
};

export type QtHolding = {
  symbol: string; name: string; kind: string; currency: string; exchange: string;
  /** Yahoo's spelling, or null when it could not be mapped. */
  yahoo: string | null;
  /** "stock" | "etf" | "other" — what the client filters and groups on. */
  group: string;
  quantity: number;
  avg_cost: Num;
  price: Num;
  market_value: number;
  market_value_base: number;
  cost: number;
  open_pnl: number;
  open_pnl_pct: Num;
  weight_pct: Num;
  /** Held in more than one account. */
  split: boolean;
  accounts: QtLot[];
};

export type QtBook = {
  as_of: string;
  base: string;
  delayed: boolean;
  fx: { rates: Record<string, number>; source: string };
  accounts: QtAccount[];
  holdings: QtHolding[];
  totals: {
    market_value: number; cash: number; equity: number; cost: number;
    open_pnl: number; open_pnl_pct: Num; positions: number; accounts: number;
    /** Residual rows too small to show, dropped but counted. */
    dust: number;
  };
  mix: { currency: { name: string; value: number; pct: Num }[];
         kind: { name: string; value: number; pct: Num }[] };
  warnings: string[];
};

export type QtStats = {
  ann_return_pct: number;
  ann_vol_pct: number;
  downside_vol_pct: Num;
  sharpe: Num;
  sortino: Num;
  max_drawdown_pct: number;
  beta: Num;
  alpha_pct: Num;
  r2: Num;
  tracking_error_pct: Num;
  info_ratio: Num;
  var95_pct: number;
  worst_day_pct: number;
  up_capture_pct: Num;
  down_capture_pct: Num;
};

export type QtRisk = QtStats & {
  base: string;
  as_of: string;
  scope: QtScope;
  scope_label: string;
  /** This sleeve's share of the whole book — context covered_pct cannot give. */
  sleeve_pct: number;
  /** Holdings left out of the statistics, and why. */
  excluded: { symbol: string; reason: string }[];
  benchmark: string;
  benchmark_name: string;
  benchmark_stats: QtStats;
  sessions: number;
  from: string;
  to: string;
  /** Share of the book these statistics actually speak for. */
  covered_pct: number;
  /** Says out loud that this is today's weights replayed, not a track record. */
  basis: string;
  holdings: {
    symbol: string; name: string; weight_pct: number; ann_vol_pct: number;
    beta: Num; corr_bench: number; risk_pct: Num; ann_return_pct: number;
  }[];
  concentration: {
    positions: number; effective_n: Num; hhi: number;
    top1_pct: number; top5_pct: number;
  };
  totals: QtBook["totals"];
  warnings: string[];
};

export type QtScope = "all" | "stock" | "etf";

export type QtExposure = {
  base: string;
  as_of: string;
  total: number;
  rows: {
    sector: string; label: string; value: number; pct: number;
    from_stocks_pct: number; from_etfs_pct: number;
    holdings: { symbol: string; name: string }[];
  }[];
  /** Stocks only — an ETF publishes sector weights, never industry weights. */
  industries: { name: string; value: number; pct: Num }[];
  industry_basis: number;
  split: { stock_pct: number; etf_pct: number };
  unknown_pct: number;
  concentration: {
    sectors: number; top_sector: string | null;
    top_pct: Num; top3_pct: number;
  };
};

export type QtAllocStats = {
  ann_return_pct: number; ann_vol_pct: number;
  sharpe: Num; max_drawdown_pct: number;
};

export type QtOptimise = {
  base: string; scope: QtScope; scope_label: string; as_of: string;
  method: string; label: string; means: string;
  /** True for max-Sharpe: it needs return forecasts and overfits. */
  overfit_risk: boolean;
  cap_pct: number; min_weight_pct: number;
  sessions: number; from: string; to: string;
  basis: string;
  turnover_pct: number;
  current: QtAllocStats;
  target: QtAllocStats;
  rows: {
    symbol: string; name: string;
    current_pct: number; target_pct: number; delta_pct: number; risk_pct: number;
  }[];
  methods: { id: string; label: string; en: string;
             needs_returns: boolean; means: string }[];
  excluded: { symbol: string; reason: string }[];
  walk_forward: {
    train: { from: string; to: string; sessions: number };
    test: { from: string; to: string; sessions: number };
    rows: { method: string; label: string;
            in_sample: QtAllocStats; out_of_sample: QtAllocStats }[];
  } | null;
  walk_forward_error?: string;
};

/** A watchlist row. `market` is "CN" | "US" | "CA", or "??" for an unparseable one. */
export type WatchRef = StockRef & { market: string; at?: string | null };

export type ChainGraphPayload = {
  ticker: string;
  /** False until somebody has generated it — the normal state of a new stock. */
  generated: boolean;
  company_name?: string;
  products?: string[];
  macro_sectors?: string[];
  links?: { source: string; target: string }[];
};

export type LeadLagRow = {
  ticker: string; name: string; n_obs: number;
  beta: Num;
  relationship: string;
  signal: string;
  peak_corr: Num; peak_lag: number;
  p_t_leads_s: Num; lag_t_leads_s: number;
  p_s_leads_t: Num; lag_s_leads_t: number;
  /** Benjamini-Hochberg adjusted. The raw p is not the finding. */
  q_t_leads_s: Num; q_s_leads_t: Num; q_best: Num;
  survives_fdr: boolean;
  cointegrated: boolean;
  half_life: Num;
  /** One correlation per lag, aligned with `lags` / `lag_labels`. */
  xcorr: Num[];
};

export type LeadLagResult = {
  ticker: string; name: string;
  lookback_days: number; max_lag: number;
  sessions: number; from: string; to: string;
  lags: number[];
  lag_labels: string[];
  rows: LeadLagRow[];
  tests: {
    n: number; alpha: number; q: number;
    /** How many passed the raw threshold… */
    raw_hits: number;
    /** …against how many to expect from noise alone. */
    expected_false: number;
    survivors: number;
    method: string;
  };
  missing: { ticker: string; name: string }[];
};

export type DiscoverRow = {
  a: string; b: string;
  name_a: string; name_b: string;
  sector_a: string; sector_b: string;
  corr: number;
  /** In-sample, on the first half. */
  p_train: Num;
  /** Out-of-sample, on the half that played no part in choosing the pair. */
  p_test: Num;
  q: Num;
  survives: boolean;
  n_test: number;
  /** lead-lag only */
  leads?: "a" | "b";
  /** Per 1% the leader moves, the follower moves this many % `lag` days on. */
  lead_beta?: Num;
  /** Share of the follower's daily variance that relationship explains. */
  lead_r2?: Num; lag?: number; same_direction?: boolean;
  /** pair-trade only */
  beta?: Num; half_life?: Num; tradeable?: boolean;
};

/**
 * One search. `target` narrows it to that stock's peers, which is a cheaper
 * question than all-pairs and makes min_corr / within_sector inapplicable —
 * the server ignores both when it is set.
 */
export type DiscoverArgs = {
  kind: "pair-trade" | "lead-lag";
  lookback_days: number;
  min_corr: number;
  within_sector: boolean;
  target?: string | null;
};

export type DiscoverResult = {
  kind: "pair-trade" | "lead-lag";
  /** Served from storage rather than re-run. */
  cached?: boolean;
  generated_at?: string | null;
  /** The published session this search was built on. */
  session?: string | null;
  requested: number;
  within_sector: boolean;
  lookback_days: number;
  /** Set when the search was about one stock's peers rather than all pairs. */
  target?: string | null;
  target_name?: string | null;
  sessions: number;
  train: { from: string; to: string; sessions: number };
  test: { from: string; to: string; sessions: number };
  /** The whole point: four survivors mean nothing without the 3,160 tested. */
  funnel: {
    pairs_possible: number; pairs_correlated: number; shortlisted: number;
    /** null when a target replaced the shortlist — no filter was applied. */
    min_corr: number | null;
    targeted?: boolean;
    target?: string;
    universe: number; screened: number; retested: number;
    /** What the first-half screen saw, so an empty result can be read. */
    screen_tested?: number;
    screen_skipped?: number;
    screen_min_p?: number | null;
    screen_under_10?: number;
    /** Why tests could not run, when any could not. Null on a healthy scan. */
    screen_error?: string | null;
    /** Cleared the holdout on the RAW threshold — the counterpart to
     *  expected_by_chance, which is also uncorrected. */
    retest_hits: number;
    expected_by_chance: number; survivors: number; alpha: number;
  };
  rows: DiscoverRow[];
};


/** GET /market/macro — inflation, growth, liquidity and rates. */
export type MacroCard = {
  label: string; group: string; unit: string;
  /** The level that separates expansion from contraction, where one exists. */
  threshold: number | null;
  note: string;
  value: number; prev: Num; change: Num;
  period: string;
  history: number[];
  periods: string[];
};

export type MacroBoard = {
  cards: MacroCard[];
  groups: string[];
  /** Series that did not come back, named rather than silently absent. */
  missing: string[];
  as_of: string;
};

/** GET /market/risk — 🚦 市场风险, each tile graded by its regime percentile. */
export type RiskTile = {
  key: "turnover" | "margin" | "limits" | "valuation" | "vol";
  label: string; unit: string;
  value: Num; prev: Num;
  asof: string;
  /** Share of regime sessions at or below today, 0–100. Null on a thin sample. */
  pct: Num;
  /** Regime sessions behind the percentile. */
  n: number;
  median: Num;
  state: string;
  /** 0 nothing to flag · 1 worth watching · 2 a warning. Risk, not direction. */
  level: 0 | 1 | 2;
  note: string;
  history: Num[];
  dates: string[];
  extra: { label: string; value: Num; unit: string }[];
  /** 涨停 only: sessions since the anchor still waiting to be fetched. */
  backfill?: number;
};

export type RiskBoard = {
  tiles: RiskTile[];
  missing: string[];
  anchor: string;
  backfill: { have: number; need: number };
  flags: number;
  as_of: string;
};

/** What the front two contracts say about a commodity market. */
export type TermStructure = {
  state: "backwardation" | "contango" | "flat";
  tone: "up" | "down" | "flat";
  note: string;
  front_symbol: string; front_price: number;
  next_symbol: string; next_price: number;
  spread: number;
  roll_ann_pct: number;
  days_between: number;
  unit: string;
};

export type FuturesProduct = {
  code: string; label: string; en: string; unit: string; group: string;
};

export type CommodityBoard = {
  trade_date: string;
  board: (FuturesProduct & {
    symbol?: string;
    price: Num;
    state: TermStructure["state"] | null;
    tone?: TermStructure["tone"] | null;
    roll_ann_pct?: Num;
    spread?: Num;
  })[];
  detail: (FuturesProduct & {
    term: TermStructure | null;
    curve: { symbol: string; maturity: string; price: number;
             spread: number; spread_pct: Num; oi: number; vol: number }[];
    listed: number; shown: number; liquid_only: boolean;
  }) | null;
  products: FuturesProduct[];
};


/** GET /questrade/transactions — one calendar year of account activity. */
export type QtActivity = {
  /** Trade date: the date of disposition, which fixes the tax year. */
  date: string;
  settled: string;
  type: string;
  type_label: string;
  action: string;
  symbol: string;
  description: string;
  quantity: Num;
  price: Num;
  gross: Num;
  commission: Num;
  net: Num;
  currency: string;
  /** Matched against the opposite leg in another of the user's accounts. */
  internal: boolean;
};

export type QtAccountLedger = {
  id: string;
  /** Last four only — enough to tell two accounts apart, not an account number. */
  tail: string;
  type: string;
  label: string;
  /** Tax-sheltered: gains not reportable, losses not claimable. */
  registered: boolean;
  rows: QtActivity[];
  summary: {
    count: number;
    by_type: {
      type: string; type_label: string; count: number;
      by_currency: { currency: string; net: number; count: number;
                     internal_net: number; external_net: number }[];
    }[];
  };
};

export type QtTransactions = {
  year: number;
  /** True when the year is still running, so totals are not final. */
  partial: boolean;
  through: string;
  accounts: QtAccountLedger[];
  internal_transfers: { amount: number; currency: string; date: string;
                        from: string; to: string }[];
  summary: QtAccountLedger["summary"];
  types: { type: string; label: string }[];
};


/** GET /calendar/economic — a week of global macro releases. */
export type EcoEvent = {
  /**
   * The instant, offset included ("2026-10-08T02:00:00+08:00"). Null only
   * when Tushare gave no time. This is what decides which day the event
   * belongs to for the viewer — `date` below is Tushare's Beijing label and
   * is a different calendar day for 28% of a typical week outside UTC+8.
   */
  at: string | null;
  /** Beijing date and clock, as Tushare reports them. */
  date: string; time: string;
  country: string; currency: string;
  event: string;
  /** Strings, not numbers: Tushare bakes the unit in ("4.9%", "6.58%"). */
  value: string | null; prev: string | null; forecast: string | null;
};

export type EcoWeek = {
  from: string; to: string;
  /** The padded span actually fetched, a day either side of the week. */
  fetched_from: string; fetched_to: string;
  /** Always Asia/Shanghai — stated rather than assumed. */
  source_tz: string;
  /** Flat: which day each one belongs to depends on the viewer. */
  events: EcoEvent[];
  total: number;
};

/** One index's session for a release: closed with its move, or still ahead. */
export type EcoReaction = {
  /** The session's date on that exchange's own calendar. */
  day: string;
  /** Close-to-close %, once the session has closed. */
  ret?: number;
  /** |ret| ÷ the mean |ret| of the 60 sessions before — 1.0 is a normal day. */
  x?: number | null;
  done: boolean;
};

export type EcoIndexMeta = { code: string; label: string; market: "US" | "CN" };

/** GET /calendar/economic/index — daily candles for the chart under the calendar. */
export type EcoIndexBars = {
  code: string; label: string; market: "US" | "CN";
  dates: string[]; o: number[]; h: number[]; l: number[]; c: number[];
};

export type EcoHistoryRow = {
  at: string;
  event: string;
  value: string | null;
  forecast: string | null;
  prev: string | null;
  surprise: number | null;
  /** Above (1), below (−1) or at (0) forecast; direction, not good or bad. */
  dir: -1 | 0 | 1 | null;
  react: Record<string, EcoReaction | null>;
};

export type EcoHistorySummary = {
  n: number;
  mean_x: number | null;
  mean_abs: number | null;
  /** Share of sessions that closed up. */
  up: number | null;
  above: { n: number; ret: number | null };
  below: { n: number; ret: number | null };
};

/** GET /calendar/economic/history — one series, every stored release, one index. */
export type EcoHistory = {
  country: string;
  series: string;
  indexes: EcoIndexMeta[];
  /** Newest first. */
  rows: EcoHistoryRow[];
  summary: Record<string, EcoHistorySummary>;
};

/** GET /calendar/earnings — watchlist disclosure dates for one period. */
export type EarningsRow = {
  t: string; code: string; n: string;
  /** CN comes from Tushare's filing calendar, NA from Yahoo's estimates. */
  market: "CN" | "NA";
  date: string | null;
  status: "reported" | "scheduled" | "overdue" | "unknown";

  /** A-shares only. */
  pre_date?: string | null;
  actual_date?: string | null;
  ann_date?: string;
  /** The company filed on a different day than it had estimated. */
  moved?: boolean;

  /** US and Canada only. 盘前 / 盘后 / 盘中 — the hour a date alone loses. */
  when?: string;
  eps_estimate?: number | null;
  eps_reported?: number | null;
  surprise_pct?: number | null;
  /** Yahoo does not say whether a future date is confirmed. */
  estimated?: boolean;
};

export type EarningsCalendar = {
  period: string;
  /** Both markets, merged and sorted by date. */
  rows: EarningsRow[];
  cn_rows: EarningsRow[];
  na_rows: EarningsRow[];
  by_date: { date: string; rows: EarningsRow[] }[];
  /** Months holding anything, busiest first. */
  months: { ym: string; count: number }[];
  /** Which month the grid should open on — the busiest, not today's. */
  focus: string;
  /** Watched names with nothing scheduled, per market. */
  missing: { cn: string[]; na: string[] };
  counts: Partial<Record<EarningsRow["status"], number>>;
  watched: { cn: number; na: number; total: number };
  periods: { label: string; end: string }[];
};


/** GET /questrade/symbols — everything traded in the window, held or not. */
export type QtTradedSymbols = {
  symbols: {
    symbol: string; trades: number; activity: number;
    first: string; last: string; accounts: string[];
  }[];
  years: number[];
};

/** GET /questrade/activity — every record for one symbol. */
export type QtSymbolActivity = {
  symbol: string;
  years: number[];
  rows: (QtActivity & { account: string; account_id: string;
                        registered: boolean })[];
  summary: QtAccountLedger["summary"];
  /**
   * Quantity-weighted simple averages, per currency. NOT an adjusted cost
   * base and not a profit figure — see questrade_api._position.
   */
  position: {
    by_currency: { currency: string; bought: number; sold: number;
                   net: number; avg_buy: Num; avg_sell: Num }[];
  };
  trade_count: number;
  accounts: string[];
  first: string | null;
  last: string | null;
};

/**
 * GET /questrade/price/{ticker} — raw daily closes (split- but NOT
 * dividend-adjusted, so fills can sit on them), dividend ex-dates and splits,
 * from 1 January of the oldest year the activity search covers.
 */
export type QtPriceHistory = {
  symbol: string;
  start: string;
  closes: [string, number][];
  dividends: { ex_date: string; amount: number }[];
  splits: { date: string; ratio: number }[];
};

/** GET /questrade/trade-marks/{ticker} — your own fills, for the price chart. */
export type QtTradeMarks = {
  symbol: string;
  marks: {
    date: string; side: "buy" | "sell"; quantity: number;
    price: Num; currency: string; account: string;
  }[];
  years: number[];
  accounts: string[];
};


/** GET /watchlist/board — the watchlist with something to watch. */
export type WatchRow = {
  t: string; n: string; code: string;
  market: string;
  at?: string | null;
  price: Num;
  /** Percent moves. `chg_pct` is one session. */
  chg_pct: Num;
  chg_5d_pct: Num;
  chg_20d_pct: Num;
  /** Closes, oldest first. Adjusted, so a 转增 does not draw a cliff. */
  spark: number[];
  /** The bar the price came from — may be today and still running. */
  last_bar: string | null;
  /**
   * Null for A-shares, whose bar is published after the close. For US and
   * Canada it says whether the last bar is a finished session.
   */
  session: { complete: boolean; elapsed_pct: number; local_time: string } | null;
  /** From the nightly scan. A-shares only — nothing scans the NA list yet. */
  rsi: Num;
  signals: { id: string; label: string; dir: string; group: string }[];
  signal_count: number;
  scan_date: string | null;
};

export type WatchBoard = {
  rows: WatchRow[];
  as_of: string;
  counts: { total: number; priced: number; cn: number; na: number };
  scan_date: string | null;
  spark_points: number;
};


/** POST /calendar/economic/explain — one read of a hand-picked set. */
export type EcoRead = {
  read: {
    headline?: string;
    /** False when the selection does not add up to a theme — and says why. */
    coherent?: boolean;
    coherence_note?: string;
    overall?: string;
    themes?: { theme: string; read: string; events?: string[] }[];
    most_important?: { event: string; why: string }[];
    watch_next?: string[];
    what_would_change_it?: string;
  };
  count: number;
  released: number;
  upcoming: number;
  span: [string, string];
  cached?: boolean;
};

/** /seasonality — each full year on one Jan–Dec axis. See seasonality.py. */
export type SeasonWindow = {
  start: number; weeks: number; dir: "up" | "down";
  from: string; to: string;
  per_year: Record<string, number>;
  mean: number;
  /** The weakest qualifying year's move, signed. */
  weakest: number;
  hits: number;
  z: number;
  /** Share of shuffled calendars whose best window was at least this strong. */
  p: number;
};

export type SeasonAhead = {
  days: number; from: string; to: string;
  per_year: Record<string, number>; mean: number | null; ups: number; n: number;
};

export type SeasonBasis = {
  /** year → [[day slot 0..365, cumulative %], …] */
  daily: Record<string, [number, number][]>;
  avg_daily: number[];
  /** year → 52 weekly % (null = not yet this year) */
  weekly: Record<string, (number | null)[]>;
  traded: Record<string, boolean[]>;
  week_stats: { mean: number; median: number; ups: number; n: number }[];
  monthly: Record<string, (number | null)[]>;
  month_stats: { mean: number; ups: number; n: number }[];
  windows: SeasonWindow[];
  significance: {
    p_best: number; shuffles: number; observed_z: number; null_median_z: number;
    verdict: "strong" | "weak" | "none";
  };
  ahead: SeasonAhead[];
  ytd: { as_of: string; now: number | null; past: Record<string, number | null>;
         mean: number | null; rank: number | null; of: number } | null;
  spring: { year: number; date: string; before: number; after: number | null }[];
  /** A-shares: kind → sessions ("5" | "10") → per-year rows and summaries.
   *  Absent from a backend older than this field. */
  holidays?: Record<string, Record<string, HolidayBlock>>;
  conclusions: string[];
};

export type Seasonality = {
  ticker: string; market: string; up_is_red: boolean; benchmark_name: string;
  years: { year: number; full: boolean; regime: "pre" | "pivot" | "post" | null }[];
  current_year: number;
  skipped: number[];
  as_of: string;
  week_labels: string[];
  spring_dates: Record<string, string>;
  abs: SeasonBasis;
  excess: SeasonBasis | null;
};

export type HolidaySide = {
  mean: number; median: number; ups: number; n: number;
  /** Share of random same-length stretches in the same years with a median move at least this big. */
  p: number | null;
  /** The year pulling the mean away from the typical year, when one is. */
  outlier: { year: number; value: number } | null;
};

export type HolidayBlock = {
  rows: { year: number; date: string; last_before: string; reopen: string | null;
          before: number; after: number | null }[];
  before: HolidaySide | null;
  after: HolidaySide | null;
};

/** /basket/seesaw — see seesaw.py. Returns are in %; `resid` is after beta × index. */
export type SeesawRes = {
  n: number;
  significant_at: number | null;
  significant_min: number | null;
  dates: string[];
  returns: Record<string, (number | null)[]>;
  resid: Record<string, (number | null)[]> | null;
  betas: Record<string, number | null>;
  raw_corr: (number | null)[][];
  resid_corr: (number | null)[][] | null;
  opposite_raw: (number | null)[][];
  opposite_resid: (number | null)[][] | null;
  avg_raw: number | null;
  avg_resid: number | null;
  roll: number;
  strongest?: { a: string; b: string; corr: number | null; opposite: number | null;
                recent_corr: number | null; recent_n: number };
};

export type SeesawCampStats = {
  between: number | null; within_a: number | null; within_b: number | null;
  opposite: number | null; recent: number | null; n: number;
};

export type Seesaw = {
  symbols: string[]; labels: Record<string, string>; benchmark: string | null;
  market: string; up_is_red: boolean; window: string; from: string; to: string;
  daily: SeesawRes; weekly: SeesawRes;
  camps: {
    a: string[]; b: string[]; confirmed: boolean; oos_threshold: number | null;
    /** Not confirmed on the first half, but clearly opposed lately. Absent from older backends. */
    emerging?: boolean;
    daily: SeesawCampStats; weekly: SeesawCampStats | null;
    out_of_sample: { corr: number | null; same_split: boolean; half_from: string };
    spread: (number | null)[]; spread_dates: string[];
  } | null;
  conclusions: string[];
};

/** /basket/swing — see swing.py. Moves in %; multiples are capture ratios. */
export type SwingStat = {
  vol_annual_pct: number | null; avg_abs_daily_pct: number | null;
  up_day_avg_pct?: number | null; down_day_avg_pct?: number | null;
  beta?: number | null;
  /** Average move on index-up days ÷ the index's average up-day move. */
  beta_up?: number | null;
  beta_down?: number | null;
  asymmetry?: number | null;
  resid_vol_daily_pct?: number | null;
};

export type SwingMoves = {
  fall: number | null; reb20: number | null; reb60: number | null;
  reb20_confirm: number | null; reb60_confirm: number | null;
};

export type Swing = {
  symbols: string[]; labels: Record<string, string>; benchmark: string | null;
  market: string; up_is_red: boolean; window: string; from: string; to: string;
  threshold: number; entry: "trough" | "confirm"; horizons: number[];
  stats: Record<string, SwingStat>;
  episodes: {
    peak: string; trough: string; turned: string | null; open: boolean; confirm: string | null;
    market: SwingMoves; stocks: Record<string, SwingMoves>;
  }[];
  summary: Record<string, { avg_fall: number | null; avg_rebound: number | null;
    ratio: number | null; beat: number; n: number } | null>;
  now: { dd_from_high_pct: number | null; high_date: string; off_low_pct: number | null;
         in_drawdown: boolean } | null;
  history_from: string;
  episode_count: number;
  conclusions: string[];
};

/** /strategies/chain — 接力与背离 along a chain of 板块 legs. See chain_rotation.py. */
export type ChainEvent = {
  date: string; leader_z: number | null; leader_pct: number | null;
  path: (number | null)[]; end: number | null; followed: boolean;
};

export type ChainCell = {
  leader: string; follower: string; n: number;
  /** Follower's move in the leader's direction, in its own σ, above its norm. + = followed. */
  excess: number | null;
  follow_rate: number | null;
  p: number | null; q: number | null; stable: boolean;
  first: number | null; second: number | null; first_n?: number; second_n?: number;
  up: number | null; down: number | null; n_up: number; n_down: number;
  curve: (number | null)[] | null; base_curve: (number | null)[] | null;
  events: ChainEvent[];
};

export type ChainEpisode = {
  start: string; end: string; days: number; open: boolean; complete?: boolean;
  days_to_peak?: number; peak_gain_pct?: number | null;
  fall_after_peak_pct?: number | null; fwd20_pct?: number | null;
};

export type ChainDivergence = {
  up: string; down: string; episodes: ChainEpisode[];
  control: { n_days: number; fwd20_mean: number | null; fwd20_neg_share: number | null };
  episodes_fwd20_mean: number | null; p_lower: number | null;
  now: { diverging: boolean; days: number; up_weak: boolean; down_strong: boolean;
         down_off_high_pct: number | null };
  mask: boolean[];
};

export type ChainLive = {
  leg: string; date: string; z: number | null; pct: number | null; direction: "up" | "down";
  followers: { follower: string; horizon: number; excess: number | null; follow_rate: number | null;
               n: number; q: number | null; stable: boolean; since: number | null; days_since: number }[];
};

export type ChainResult = {
  legs: { name: string; tickers: string[]; beta: number | null }[];
  k: number; lookback: number;
  dates: string[];
  index: Record<string, (number | null)[]>;
  bench: (number | null)[];
  breadth: (number | null)[];
  z: Record<string, (number | null)[]>;
  relay: Record<string, ChainCell[]>;
  live: ChainLive[];
  divergence: ChainDivergence[];
  conclusions: string[];
  missing: string[];
};

/** /sector-cycle — see sector_cycle.py. Oscillator values are in σ of each 板块's own spread. */
export type CyclePhase = "up" | "topping" | "down" | "bottoming";

export type CycleRow = {
  sector: string; beta: number | null;
  osc: number | null; slope: number | null;
  phase: CyclePhase | null; days: number; typical: number | null;
  typical_all: Partial<Record<CyclePhase, number | null>>;
  last_cross: { dir: "up" | "down"; date: string; days_ago: number } | null;
  spark: (number | null)[];
};

export type CyclePair = {
  a: string; b: string; best_lag: number; best_corr: number | null; corr0: number | null;
  p: number | null; q: number | null; opposite: number | null; opposite_expected: number | null;
};

export type SectorCycle = {
  basis: "abs" | "rel"; start: string; end: string; days: number;
  board: CycleRow[]; pairs: CyclePair[]; spark_dates: string[];
  phases: Record<CyclePhase, string>;
};

export type CycleFollow = {
  events: number; hits: number; rate: number | null; chance: number | null;
  median_offset: number | null; p: number | null;
};

export type CyclePairDetail = {
  a: string; b: string; basis: "abs" | "rel"; dates: string[];
  osc_a: (number | null)[]; osc_b: (number | null)[];
  opposite_mask: boolean[];
  cross_a: { up: number[]; down: number[] }; cross_b: { up: number[]; down: number[] };
  lag: { best_lag: number; best_corr: number | null; corr0: number | null; p: number | null;
         null_median: number | null; curve: (number | null)[]; lags: number[] };
  opposite: { share: number | null; expected: number | null; p: number | null };
  a_up_b_down: CycleFollow; a_down_b_up: CycleFollow;
  now: Record<"a" | "b", { phase: CyclePhase | null; osc: number | null;
    last_cross: { dir: "up" | "down"; date: string; days_ago: number } | null }>;
  conclusions: string[];
};

/** /market/us-etf — see us_etf.py. Percentages in %, ranks 0–100 within the ETF's own history. */
export type EtfAfter = {
  episodes: number; median: number | null; down_share: number | null; worst_median: number | null;
  base_median: number | null; base_down_share: number | null; dates: string[];
};

export type EtfRow = {
  ticker: string; name: string; group: string; price: number | null; date: string;
  ret: { "1d": number | null; "5d": number | null; "1m": number | null; "3m": number | null;
         "1y": number | null; ytd: number | null };
  d50: number | null; d200: number | null; slope200: number | null;
  golden: boolean; cross_days: number | null; state: "多头" | "回调" | "反弹" | "空头";
  hi52: number | null; lo52: number | null; from_high: number | null; range_pos: number | null;
  /** Where today's distance from the 200-day sits in the ETF's own history, 0–100. */
  stretch_rank: number | null; history_years: number | null;
  /**
   * The same reading a week, a month and three months ago, ranked on the
   * same history as today's. Absent from an API older than the page.
   */
  stretch_then?: Partial<Record<"1w" | "1m" | "3m", { rank: number | null; d200: number | null } | null>>;
  vol20: number | null; vol_rank: number | null; rs_3m: number | null;
  after: EtfAfter | null;
  spark: (number | null)[]; spark_ma200: (number | null)[];
  /** Set on 我的指数 rows: the 自建指数 this row reads. */
  index_id?: number; method?: string;
  /** Set on a US 我的指数 row while its price and 1-day change are the live session's, not a stored close. */
  live?: { open: boolean; as_of: string | null; session: string; ref_date: string };
  /** Set when the readings use the same rules replayed from earlier than the index starts. */
  extended_from?: string | null;
  /** 我的指数 only: what 相对 is measured against when it is the index's own comparison. */
  rs_vs?: string | null;
};

export type UsEtfBoard = {
  as_of: string; session: "live" | "closed"; groups: string[]; rows: EtfRow[];
  breadth: { n: number; above200: number; above50: number; golden: number; near_high: number;
             median_d200: number | null; stretched: string[]; washed_out: string[] };
  conclusions: string[]; missing: string[];
  market?: BoardMarket; bench?: string; bench_name?: string;
};

export type BoardMarket = "US" | "CN";

/** The caller's own indexes in one market, as board rows. */
export type MineBoard = {
  rows: EtfRow[];
  young: { id: number; name: string; days: number; hold?: boolean }[];
  failed: { id: number; name: string; error: string }[];
};

export type UsEtfDetail = {
  ticker: string; name: string; dates: string[];
  close: (number | null)[]; ma50: (number | null)[]; ma200: (number | null)[];
  stretch: (number | null)[]; bands: Partial<Record<"10" | "50" | "90", number | null>>;
  /** 自建指数 only: where the replayed history begins, and where the index itself starts. */
  extended_from?: string | null; start?: string;
};

// ── 自建指数 ──────────────────────────────────────────────────────────────────
export type IndexMethod = "equal" | "equal_hold" | "cap" | "cap_capped" | "price" | "inv_vol";
export type IndexRebalance = "M" | "Q" | "H" | "Y" | "never";

export type CustomIndexRef = {
  id: number; name: string; market: "CN" | "US"; method: IndexMethod; rebalance: IndexRebalance;
  cap_pct: number | null; base_date: string; created_at: string; rules_updated_at: string;
  /** The industry ETF / theme index it is compared with; null = the broad market. */
  bench?: string | null; bench_label?: string;
  /** Still the day it was made: members can be back-dated or deleted outright. After it, changes count from today. */
  settling: boolean;
  members?: number;
};

export type CustomIndexList = {
  indexes: CustomIndexRef[];
  methods: Record<IndexMethod, { label: string; hint: string }>;
  rebalance: Record<IndexRebalance, string>;
  benches: Record<"US" | "CN", { code: string; name: string; group: string }[]>;
};

export type IndexWindow = "1d" | "5d" | "1m" | "3m" | "all";

export type IndexMember = {
  id: number; ticker: string; name: string;
  status: "active" | "halted" | "pending" | "nodata" | "removed" | "delisted";
  weight: number | null; target: number | null;
  price: number | null; ret_1d: number | null;
  contrib: Record<IndexWindow, number | null>;
  added_on: string; removed_on: string | null; exit_price: number | null;
};

export type IndexEvent = {
  date: string; kind: "start" | "add" | "remove" | "rebalance";
  ticker?: string; name?: string; reason?: "user" | "delisted"; turnover?: number | null; n?: number;
};

type IndexRet = Record<"1d" | "5d" | "1m" | "3m" | "1y" | "ytd" | "all", number | null>;

/** Over a window: the move made between closes and opens (overnight) and within sessions. */
export type IndexSplit = { gap: number | null; session: number | null } | null;

export type CustomIndexDetail = {
  index: CustomIndexRef;
  /** Today in the index's market. */
  today: string;
  /** The close a membership change made now takes effect at: today's, or the next once today's is stored. */
  effective: string;
  as_of: string; start: string; live_from: string | null;
  method_label: string; rebalance_label: string; bench_label: string;
  /** Set when the chosen comparison could not be read and the market was used instead. */
  bench_note?: string | null;
  stats: { level: number | null; ret: IndexRet; vol: number | null; max_dd: number | null;
           max_dd_date: string | null; dd_now: number | null; d200: number | null;
           split: Record<"1d" | "1m" | "3m" | "1y", IndexSplit>;
           /** Members' combined turnover on the latest day, in yuan or dollars; and against its 20-day average. */
           amount: number | null; amount_x20: number | null };
  bench_ret: IndexRet | null;
  chart: { dates: string[]; level: (number | null)[]; ma200: (number | null)[]; bench: (number | null)[] | null };
  members: IndexMember[];
  events: IndexEvent[];
  guessed_caps: string[];
  next_rebalance: string | null;
  hold: boolean;
};

export type IndexRulesBody = {
  name: string; method: IndexMethod; rebalance: IndexRebalance; cap_pct: number | null; base_date: string;
  bench?: string | null;
};

/** 价值区间 — /zones/{ticker}. */
export type ZonePeriod = {
  from: string; to: string; sessions: number; days: number; avg: number | null;
  /** Medians over this stay's sessions inside the zone (null when under half have a value). */
  pe?: number | null; g1?: number | null; g3?: number | null; peg1?: number | null; peg3?: number | null;
};
/** One report behind the growth series, with its arithmetic. Profits in yuan. */
export type ZoneReport = {
  end_date: string; ann_date: string; effective: string;
  profit: number | null; ytd_yoy: number | null;
  ttm: number | null; ttm_prev: number | null; g1: number | null;
  base3_end: string | null; base3_ttm: number | null; g3: number | null;
  used: boolean; replaced_by: string | null;
};
export type PriceZone = {
  id: number; rank: number;
  lo: number; hi: number; peak: number;
  days: number; share: number;
  recent_days: number; recent_share: number;
  visits: number; longest: number;
  first: string | null; last: string | null;
  pe: number | null; pe_price: number | null;
  /** Median PEG while in the zone — on 1-year TTM growth and on the 3-year compound rate — and that PEG on today's numbers. */
  peg1: number | null; peg1_price: number | null;
  peg3: number | null; peg3_price: number | null;
  /** Median earnings growth (fraction) the market could see while in the zone. */
  g1: number | null; g3: number | null;
  /** Growth (fraction) today's PE implies if priced at the zone's PEG: PE_now / (PEG_then × 100). */
  peg1_implied: number | null; peg3_implied: number | null;
  periods: ZonePeriod[];
};
export type PriceZones = {
  ticker: string; market: string; up_is_red: boolean; currency_symbol: string; has_pe: boolean;
  asked_from: string; start: string; profile_start: string; end: string;
  listed_late: boolean; ipo_skipped: number; sessions: number;
  dates: string[]; close: (number | null)[];
  profile: { price: (number | null)[]; time: (number | null)[]; volume: (number | null)[] };
  value_area: { lo: number; hi: number; poc: number; share: number };
  settled: number;
  zones: PriceZone[];
  has_growth: boolean;
  /** Each day's PE, growth as known that day, and PEG — aligned to `dates`. */
  valuation: Record<"pe" | "g1" | "g3" | "peg1" | "peg3", (number | null)[]> | null;
  reports: ZoneReport[];
  now: { close: number; date: string; pe: number | null;
         peg1: number | null; peg3: number | null; g1: number | null; g3: number | null;
         /** The report period the current growth is from, YYYYMMDD. */
         growth_period: string | null;
         zone: number | null; above: number | null; below: number | null };
};

/** GET /fair-value/{ticker} — 估值, A-shares. See fair_value.py. */
export type FvBand = { lo: number; mid: number; hi: number; n: number };
export type FvRange = { lo: number; mid: number; hi: number };
export type FvMethodKey = "pe" | "peg1" | "peg3";
export type FvMethod = {
  /** 25th / 50th / 75th percentile on the normal days. */
  band: FvBand | null;
  /** Today's price at that band. */
  fair: FvRange | null;
  /** The growth today's PE implies at that band (PEG only). */
  implied: FvRange | null;
  /** Median growth on the normal days the band was paid on. */
  growth_then: number | null;
  /** Why there is no fair price, when there is none. */
  why: string | null;
  /** PE only: growth now well below the normal days', so the band overstates. */
  slowed?: boolean;
};
export type FvCall = "under" | "fair" | "over" | "mixed";
export type FairValue = {
  ticker: string;
  market: {
    code: string; label: string; cut: number; lo: number; hi: number;
    now: number; now_pct: number; now_state: -1 | 0 | 1; from: string; to: string;
    excluded: { from: string; to: string; kind: "high" | "low" }[];
  };
  start: string; end: string; sessions: number; normal_sessions: number;
  now: { price: number; pe: number | null; g1: number | null; g3: number | null; period: string | null };
  methods: Record<FvMethodKey, FvMethod>;
  primary: FvMethodKey | null;
  verdict: { method: FvMethodKey; call: FvCall; gap_mid: number; to_lo: number; to_hi: number } | null;
  implied: (FvRange & { method: FvMethodKey; actual: number | null; call: Exclude<FvCall, "mixed"> | null }) | null;
  scenarios: { key: "g3" | "g1" | "forecast"; label: string; growth: number | null; period: string | null;
               lo: number | null; mid: number | null; hi: number | null; upside: number | null }[];
  scenario_basis: FvMethodKey | null;
  cyclical: { flag: boolean; flips: number; losses: number };
  confidence: "ok" | "low" | "none";
  chart: { dates: string[]; market_pe: (number | null)[]; pe: (number | null)[];
           peg1: (number | null)[]; peg3: (number | null)[]; normal: boolean[] };
};

/** GET /market/stock-bond — 股债跷跷板. See stock_bond.py. */
export type StockBondSide = "equity" | "bond";
export type StockBondLeg = {
  from: string; to: string; sessions: number; side: StockBondSide;
  ratio_pct: number | null; equity_pct: number | null; bond_pct: number | null;
  /** When the turn that began this leg could first be known (later than `from`). */
  start_confirmed: string | null;
  end_confirmed: string | null;
  open: boolean;
};
export type StockBond = {
  market: "CN" | "US"; label: string; up_is_red: boolean; pct: number;
  equity: { code: string; label: string }; bond: { code: string; label: string };
  from: string; to: string;
  now: {
    ratio: number; side: StockBondSide; since: string; sessions: number;
    ratio_pct: number | null; equity_pct: number | null; bond_pct: number | null;
    confirmed: string | null; recent_pct: number | null;
    corr: number | null; corr_pct: number | null;
    extreme: number | null; extreme_date: string; from_extreme: number | null;
    /** The ratio level that would confirm the next turn, and the move from here to it. */
    line: number | null; need: number | null;
  };
  typical: { equity: number | null; bond: number | null };
  legs: StockBondLeg[];
  chart: { dates: string[]; ratio: (number | null)[]; equity: (number | null)[];
           bond: (number | null)[]; corr: (number | null)[] };
};

/** GET /admin/index-health — 指数体检. See index_audit.py. */
export type IndexIssue = {
  d: string; kind: "missing" | "halted" | "mismatch"; detail: string;
  tickers?: string[]; stored?: number; expected?: number; diff?: number;
};
export type IndexHealthRow = {
  id: number; name: string; market: "US" | "CN"; user: number | null;
  /** null: could not be checked (see error). */
  ok: boolean | null; error?: string;
  since?: string; issues?: IndexIssue[]; checked?: number; unverifiable?: number;
  behind?: number; behind_from?: string | null; last?: string | null; latest?: string | null;
  repair_from?: string | null;
};
export type IndexHealth = { checked_at: string; sessions: number; indexes: IndexHealthRow[] };
