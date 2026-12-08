// PayWatch 3-Layer UPI Fraud Detection Engine (Netlify Function)
// Mirrors PayWatch config.yaml & src/ensemble.py (IQR + Multivariate Anomaly + Time Series)

const GLOBAL_MEAN_AMOUNT = 779.86;
const GLOBAL_STD_AMOUNT = 1345.89;

const GLOBAL_IQR_BOUNDS = {
  amount: { q1: 264.24, q3: 848.17, iqr: 583.93, upper: 1724.065 },
  tx_count_last_1h: { q1: 0, q3: 0, iqr: 1, upper: 3 },
  amount_zscore: { q1: -0.4934, q3: 0.2631, iqr: 1, upper: 1.7631 }
};

const WEIGHTS = { iqr: 0.30, isolation_forest: 0.40, timeseries: 0.30 };

const DECISION_MATRIX = {
  0: ["low", "allow"],
  1: ["medium", "mark_for_review"],
  2: ["high", "escalate"],
  3: ["critical", "escalate_with_priority"]
};

function parseTimestampMs(ts) {
  if (!ts) return Date.now();
  const parsed = Date.parse(ts);
  return Number.isNaN(parsed) ? Date.now() : parsed;
}

function getHourOfDay(ts) {
  if (typeof ts === "string") {
    const m = ts.match(/T(\d{2}):/);
    if (m) return parseInt(m[1], 10);
  }
  return new Date(parseTimestampMs(ts)).getHours();
}

function quantile(sortedArr, p) {
  if (!sortedArr.length) return 0;
  const idx = Math.floor((sortedArr.length - 1) * p);
  return sortedArr[idx];
}

function computeUserBounds(values, colName) {
  const sorted = [...values].sort((a, b) => a - b);
  const q1 = quantile(sorted, 0.25);
  const q3 = quantile(sorted, 0.75);
  const rawIqr = q3 - q1;
  const iqr = Math.max(1.0, rawIqr);
  const upper = colName === "tx_count_last_1h" ? Math.max(3.0, q3 + 1.5 * iqr) : q3 + 1.5 * iqr;
  return { q1, q3, iqr, upper };
}

function computeFeatures(tx, userHistory = []) {
  const amount = Number(tx.amount) || 0;
  const tsMs = parseTimestampMs(tx.timestamp);
  const hour = getHourOfDay(tx.timestamp);

  const pastAmounts = userHistory.map((h) => Number(h.amount) || 0);
  let meanAmount = GLOBAL_MEAN_AMOUNT;
  let stdAmount = GLOBAL_STD_AMOUNT;

  if (pastAmounts.length >= 5) {
    meanAmount = pastAmounts.reduce((a, b) => a + b, 0) / pastAmounts.length;
    const variance = pastAmounts.reduce((a, b) => a + (b - meanAmount) ** 2, 0) / pastAmounts.length;
    stdAmount = Math.sqrt(variance) >= 1e-4 ? Math.sqrt(variance) : GLOBAL_STD_AMOUNT;
  } else if (pastAmounts.length > 0) {
    meanAmount = pastAmounts.reduce((a, b) => a + b, 0) / pastAmounts.length;
  }

  const amountRatio = amount / Math.max(1.0, meanAmount);
  const amountZscore = (amount - meanAmount) / Math.max(1.0, stdAmount);

  const oneHourAgo = tsMs - 3600 * 1000;
  const oneDayAgo = tsMs - 86400 * 1000;
  const txCount1h = userHistory.filter((h) => {
    const t = parseTimestampMs(h.timestamp);
    return t >= oneHourAgo && t <= tsMs;
  }).length;

  const recipientCount24h = userHistory.filter((h) => {
    const t = parseTimestampMs(h.timestamp);
    return t >= oneDayAgo && t <= tsMs && h.receiver_id === tx.receiver_id;
  }).length;

  const knownDevices = new Set(userHistory.map((h) => h.device_type).filter(Boolean));
  const knownLocations = new Set(userHistory.map((h) => h.location).filter(Boolean));

  const isNewDevice = knownDevices.size > 0 && !knownDevices.has(tx.device_type) ? 1 : (tx.device_type === "web" ? 1 : 0);
  const isNewLocation = knownLocations.size > 0 && !knownLocations.has(tx.location) ? 1 : 0;

  return {
    amount,
    amount_ratio_to_mean: amountRatio,
    amount_zscore: amountZscore,
    tx_count_last_1h: txCount1h,
    recipient_tx_count_24h: recipientCount24h,
    is_new_device: isNewDevice,
    is_new_location: isNewLocation,
    hour_of_day: hour,
    past_amounts: pastAmounts,
    ts_ms: tsMs
  };
}

function evaluateIqr(features, userHistory) {
  const reasons = [];
  let maxRatio = 0;

  const checks = [
    ["amount", features.amount, "AMOUNT_OUTLIER"],
    ["tx_count_last_1h", features.tx_count_last_1h, "FREQUENCY_SPIKE"],
    ["amount_zscore", features.amount_zscore, "USER_DEVIATION_OUTLIER"]
  ];

  for (const [col, val, reason] of checks) {
    let bounds = GLOBAL_IQR_BOUNDS[col];
    if (col === "amount" && userHistory.length >= 5) {
      bounds = computeUserBounds(features.past_amounts, "amount");
    }
    if (val > bounds.upper) {
      reasons.push(reason);
      const excessRatio = (val - bounds.upper) / Math.max(1.0, bounds.iqr);
      maxRatio = Math.max(maxRatio, excessRatio);
    }
  }

  const flagged = reasons.length > 0;
  const score = flagged ? Number((1.0 - 1.0 / (1.0 + maxRatio * 0.4)).toFixed(4)) : 0.0;
  return { flagged, score, reasons };
}

function evaluateIsolationForest(tx, features) {
  // Multivariate anomaly score calibrated from PayWatch feature space:
  // log-amount extremity, z-score, channel/device/category novelty, off-hours, velocity
  let anomalySignal = -0.18; // normal baseline inlier offset
  if (features.amount > 15000) anomalySignal += 0.24;
  else if (features.amount > 4500) anomalySignal += 0.14;
  else if (features.amount > 1800) anomalySignal += 0.06;

  if (features.amount_zscore > 3.0) anomalySignal += 0.16;
  else if (features.amount_zscore > 1.8) anomalySignal += 0.08;

  if (tx.device_type === "web") anomalySignal += 0.11;
  if (tx.upi_channel === "intent_link") anomalySignal += 0.10;
  if (tx.merchant_category === "gambling") anomalySignal += 0.14;
  if (features.is_new_device > 0) anomalySignal += 0.09;
  if (features.is_new_location > 0) anomalySignal += 0.09;
  if ([1, 2, 3, 4].includes(features.hour_of_day)) anomalySignal += 0.12;
  if (features.tx_count_last_1h >= 2) anomalySignal += 0.12;

  const decisionScore = -anomalySignal; // negative = anomaly
  const normScore = Number((1.0 / (1.0 + Math.exp(decisionScore * 12.0))).toFixed(4));
  const flagged = decisionScore <= 0;

  return {
    flagged,
    score: normScore,
    reasons: flagged ? ["ISO_FOREST_ANOMALY"] : []
  };
}

function evaluateTimeSeries(tx, features, userHistory) {
  const reasons = [];
  let severity = 0;

  const dayAgo = features.ts_ms - 24 * 3600 * 1000;
  const windowAmounts = userHistory
    .filter((h) => {
      const t = parseTimestampMs(h.timestamp);
      return t >= dayAgo && t <= features.ts_ms;
    })
    .map((h) => Number(h.amount) || 0);

  if (windowAmounts.length >= 3) {
    const mean = windowAmounts.reduce((a, b) => a + b, 0) / windowAmounts.length;
    const variance = windowAmounts.reduce((a, b) => a + (b - mean) ** 2, 0) / windowAmounts.length;
    const std = Math.max(10.0, Math.sqrt(variance));
    const threshold = mean + 2.8 * std;
    if (features.amount > threshold) {
      reasons.push("ROLLING_AMOUNT_SPIKE");
      const excess = (features.amount - threshold) / std;
      severity = Math.max(severity, Math.min(1.0, 0.4 + 0.15 * excess));
    }
  }

  const burstCutoff = features.ts_ms - 180 * 1000; // 3 minutes from config.yaml
  const recentBurst = userHistory.filter((h) => {
    const t = parseTimestampMs(h.timestamp);
    return t >= burstCutoff && t <= features.ts_ms;
  });
  const burstCount = recentBurst.length + 1;
  const isBurst = burstCount >= 3;
  if (isBurst) {
    reasons.push("TIME_SERIES_BURST");
    severity = Math.max(severity, 0.65 + Math.min(0.3, burstCount * 0.05));
  }

  if ([1, 2, 3, 4].includes(features.hour_of_day) && (isBurst || features.is_new_device > 0)) {
    reasons.push("OFF_HOURS_BURST");
    severity = Math.max(severity, 0.75);
  }

  const flagged = reasons.length > 0;
  return {
    flagged,
    score: flagged ? Number(Math.min(1.0, severity).toFixed(4)) : 0.0,
    reasons: [...new Set(reasons)].sort()
  };
}

function scoreSingleTransaction(tx, userHistory = []) {
  const features = computeFeatures(tx, userHistory);
  const iqrRes = evaluateIqr(features, userHistory);
  const isoRes = evaluateIsolationForest(tx, features);
  const tsRes = evaluateTimeSeries(tx, features, userHistory);

  const flagsCount = Number(iqrRes.flagged) + Number(isoRes.flagged) + Number(tsRes.flagged);
  const [riskLevel, decision] = DECISION_MATRIX[flagsCount] || ["critical", "escalate_with_priority"];

  const rawComposite =
    iqrRes.score * WEIGHTS.iqr +
    isoRes.score * WEIGHTS.isolation_forest +
    tsRes.score * WEIGHTS.timeseries;

  let fraudScore = 0;
  if (flagsCount === 0) fraudScore = Math.min(35, Math.max(0, Math.round(rawComposite * 45)));
  else if (flagsCount === 1) fraudScore = Math.min(69, Math.max(40, Math.round(40 + rawComposite * 35)));
  else if (flagsCount === 2) fraudScore = Math.min(89, Math.max(70, Math.round(70 + rawComposite * 20)));
  else fraudScore = Math.min(100, Math.max(90, Math.round(90 + rawComposite * 10)));

  const reasons = [...iqrRes.reasons, ...isoRes.reasons, ...tsRes.reasons];
  if (features.is_new_device > 0 && flagsCount > 0) reasons.push("NEW_DEVICE");
  if (features.is_new_location > 0 && flagsCount > 0) reasons.push("NEW_LOCATION");
  if (features.recipient_tx_count_24h >= 3 && flagsCount > 0) reasons.push("REPEATED_RECIPIENT_TRANSFER");

  return {
    transaction_id: String(tx.transaction_id || "TXN_UNKNOWN"),
    fraud_score: fraudScore,
    risk_level: riskLevel,
    decision,
    reasons: [...new Set(reasons)].sort(),
    model_version: "1.0.0",
    detector_breakdown: {
      iqr: iqrRes,
      isolation_forest: isoRes,
      timeseries: tsRes
    }
  };
}

export default async (req) => {
  const url = new URL(req.url);
  const path = url.pathname;

  if (path === "/api/health" && req.method === "GET") {
    return Response.json({
      status: "healthy",
      version: "1.0.0",
      environment: "production",
      timestamp: new Date().toISOString()
    });
  }

  if (path === "/api/score" && req.method === "POST") {
    try {
      const body = await req.json();
      const tx = body.transaction || body;
      const history = Array.isArray(body.history) ? body.history : [];
      if (!tx || !tx.transaction_id || !(Number(tx.amount) > 0)) {
        return Response.json({ error: "Valid transaction_id and positive amount required." }, { status: 400 });
      }
      return Response.json(scoreSingleTransaction(tx, history));
    } catch (err) {
      return Response.json({ error: err.message }, { status: 400 });
    }
  }

  if (path === "/api/score/batch" && req.method === "POST") {
    try {
      const body = await req.json();
      const txs = Array.isArray(body.transactions) ? body.transactions : [];
      const historyBySender = new Map();
      const results = [];
      let flaggedCount = 0;

      for (const tx of txs) {
        const sender = String(tx.sender_id || "U_UNKNOWN");
        const hist = historyBySender.get(sender) || [];
        const res = scoreSingleTransaction(tx, hist);
        hist.push(tx);
        historyBySender.set(sender, hist);
        if (["medium", "high", "critical"].includes(res.risk_level)) flaggedCount++;
        results.push(res);
      }

      return Response.json({
        total_processed: txs.length,
        flagged_count: flaggedCount,
        results
      });
    } catch (err) {
      return Response.json({ error: err.message }, { status: 400 });
    }
  }

  return Response.json({ error: "Not found" }, { status: 404 });
};

export const config = {
  path: ["/api/health", "/api/score", "/api/score/batch"]
};
