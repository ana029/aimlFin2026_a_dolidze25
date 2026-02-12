# DDoS Attack Detection via Regression Analysis

**Course:** AI/ML Final Project — Task 3  
**Author:** A. Dolidze  
**Log File:** [`a_dolidze25_51892_server.log`](https://github.com/your-username/task_3/blob/main/a_dolidze25_51892_server.log) — original source: [http://max.ge/aiml_final/a_dolidze25_51892_server.log](http://max.ge/aiml_final/a_dolidze25_51892_server.log)  
**Analysis Script:** [`analyze_ddos.py`](https://github.com/your-username/task_3/blob/main/analyze_ddos.py)  


---

## 🔍 Objective

Detect the time interval(s) of a DDoS (Distributed Denial of Service) attack in a web server access log using statistical regression analysis. The method identifies minutes where the observed request volume deviates significantly from the expected (predicted) baseline — a classic anomaly-detection approach.

---

## ⚠️ Result: DDoS Attack Interval

> **Attack detected:** `2024-03-22 18:05:00 → 2024-03-22 18:07:00`

| Metric | Normal Baseline | During Attack |
|---|---|---|
| Avg requests / minute | ~690 | ~14,838 |
| Peak requests / minute | 596 (median) | **15,126** |
| Unique source IPs | ~30–80 | 293 |
| Z-score of residual | < 2.5 | **4.9 – 5.2** |

The request rate spiked **21× above the normal average** during the two-minute attack window, while the number of unique source IPs simultaneously surged to 293 — consistent with a distributed volumetric attack.

---

## 📁 Dataset

| Property | Value |
|---|---|
| Log file | `a_dolidze25_51892_server.log` |
| Log period | `2024-03-22 18:00:01` — `2024-03-22 19:00:59` |
| Total log entries | 70,385 |
| Format | Apache/NGINX combined access log |
| Log fields | IP, timestamp, HTTP method, path, status code, response size, referer, user-agent, response time |

### Log Format Sample

```
194.47.181.212 - - [2024-03-22 18:01:42+04:00] "DELETE /usr/login HTTP/1.0" 303 4996
  "https://alvarado.com/..." "Mozilla/5.0 ..." 4362
```

---

## 🧮 Methodology

### 1. Log Parsing

Each log line is parsed with a regular expression that extracts the following fields: IP address, timestamp, HTTP method, URL path, status code, response body size, referer, user-agent, and response time.

```python
PATTERN = re.compile(
    r'(?P<ip>\S+) - - \[(?P<timestamp>[^\]]+)\] '
    r'"(?P<method>\S+) (?P<path>\S+) (?P<protocol>[^"]+)" '
    r'(?P<status>\d{3}) (?P<size>\d+) '
    r'"(?P<referer>[^"]*)" "(?P<useragent>[^"]*)" (?P<response_time>\d+)'
)
```

### 2. Time-Series Aggregation

All 70,385 log entries are grouped into **1-minute windows**, computing per-minute metrics:

```python
per_minute = df.groupby(df['datetime'].dt.floor('min')).agg(
    request_count=('ip', 'count'),
    unique_ips=('ip', 'nunique'),
    error_count=('status', lambda x: (x >= 400).sum()),
    avg_response_time=('response_time', 'mean')
)
```

This produces a 61-row time series (one row per minute from 18:00 to 19:00).

### 3. Polynomial Regression (Degree 3)

A **degree-3 polynomial regression** is fitted on the request count time series to model the expected "normal" traffic trend. A polynomial model is preferred over a simple linear model because real traffic has non-linear patterns (ramp-up, lunch dips, etc.).

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

X = per_minute['minute_index'].values.reshape(-1, 1)
y = per_minute['request_count'].values

poly = PolynomialFeatures(degree=3)
X_poly = poly.fit_transform(X)

lr_poly = LinearRegression()
lr_poly.fit(X_poly, y)
y_pred_poly = lr_poly.predict(X_poly)
```

**Model performance:**

| Parameter | Value |
|---|---|
| Polynomial degree | 3 |
| R² score | 0.1347 |
| Linear slope | −44.36 req/min (slight declining trend) |

> The low R² is expected and desirable: the model captures only the broad trend, leaving attack spikes as large residuals.

### 4. Residual Analysis & Anomaly Detection

The **residual** for each minute is the difference between observed and predicted request count:

```
residual_i = actual_i − predicted_i
```

Anomaly minutes are flagged when **both** conditions hold:

1. **Residual exceeds threshold:** `residual > mean(residuals) + 2.5 × std(residuals)` (equivalent to |z-score| > 2.5)
2. **Count exceeds IQR upper fence:** `count > Q3 + 1.5 × IQR`

```python
threshold = residuals_poly.mean() + 2.5 * residuals_poly.std()   # = 5,948 req/min
Q1, Q3  = np.percentile(y, [25, 75])
IQR     = Q3 - Q1
upper_bound = Q3 + 1.5 * IQR                                      # = 1,530 req/min

anomaly_mask = (residuals_poly > threshold) & (y > upper_bound)
```

The **2.5σ threshold** is a standard choice in network anomaly detection: it is stringent enough to avoid false positives during short normal bursts yet sensitive enough to catch a volumetric DDoS.

### 5. Interval Grouping

Consecutive anomaly minutes within a 2-minute gap are merged into a single attack interval:

```python
for t in anomaly_times[1:]:
    if (t - end).seconds <= 120:
        end = t            # extend current interval
    else:
        attack_intervals.append((start, end + pd.Timedelta(minutes=1)))
        start = t; end = t
```

---

## 📊 Visualizations

![DDoS Analysis Dashboard](ddos_analysis.png)

The dashboard contains six panels:

| Panel | Description |
|---|---|
| **Top: Request Rate** | Full time series with polynomial regression fit, IQR bound, and red DDoS zones |
| **Middle-left: Residuals** | Bar chart of per-minute regression residuals; red bars = anomalies |
| **Middle-right: Z-Scores** | Z-scores of residuals; values above 2.5 are highlighted in red |
| **Bottom-left: Unique IPs** | Unique source IP count per minute — spikes during the attack |
| **Bottom-right: Error Rate** | HTTP 4xx/5xx error percentage per minute |
| **Scatter: Regression Fit** | Minute-index vs. request count with both linear and polynomial fits overlaid |

---

## 📋 Key Findings

```
Log period        : 2024-03-22 18:00:01 — 2024-03-22 19:00:59
Total requests    : 70,385
Normal avg/min    : ~690 requests
Attack avg/min    : ~14,838 requests  (+2,051%)
Peak req/min      : 15,126
Attack window     : 2024-03-22 18:05:00 → 18:07:00  (2 minutes)
Z-scores          : 4.90 (18:05) and 5.21 (18:06)
Threshold used    : 5,948 req/min  (mean + 2.5σ)
IQR upper bound   : 1,530 req/min
Unique IPs attack : 293 per minute  vs. ~30–80 normally
```

---

## ▶️ Reproducibility

### Requirements

```
python >= 3.9
pandas
numpy
matplotlib
scikit-learn
scipy
```

Install with:
```bash
pip install pandas numpy matplotlib scikit-learn scipy
```

### Run

```bash
python analyze_ddos.py
```

The script will:
1. Parse the log file from `LOG_PATH`
2. Aggregate metrics per minute
3. Fit polynomial regression
4. Detect anomalies via residual z-scores
5. Print detected attack intervals to stdout
6. Save `ddos_analysis.png` (visualization dashboard)
7. Save `stats.json` (numeric summary)

---

## 📌 Conclusion

Using polynomial regression on the per-minute request time series, we identified **one DDoS attack interval**:

> **`2024-03-22 18:05:00 → 18:07:00`** — a 2-minute volumetric burst where the request rate reached **15,126 req/min** (z-score ≈ 5.2), more than 21× the baseline traffic of ~690 req/min. The simultaneous spike in unique source IPs (293) confirms a distributed origin consistent with a DDoS attack.

After 18:07 the traffic returned to its normal baseline, suggesting the attack was brief but intense.

---
