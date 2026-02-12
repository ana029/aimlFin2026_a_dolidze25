"""
DDoS Attack Detection via Regression Analysis
Web Server Log File: a_dolidze25_51892_server.log
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from scipy import stats
import re
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. LOAD & PARSE LOG FILE
# ─────────────────────────────────────────────
LOG_PATH = "logs.txt"

# Regex pattern for the log format
PATTERN = re.compile(
    r'(?P<ip>\S+) - - \[(?P<timestamp>[^\]]+)\] '
    r'"(?P<method>\S+) (?P<path>\S+) (?P<protocol>[^"]+)" '
    r'(?P<status>\d{3}) (?P<size>\d+) '
    r'"(?P<referer>[^"]*)" "(?P<useragent>[^"]*)" (?P<response_time>\d+)'
)

records = []
with open(LOG_PATH, 'r') as f:
    for line in f:
        m = PATTERN.match(line.strip())
        if m:
            records.append(m.groupdict())

df = pd.DataFrame(records)

# Parse timestamps (strip timezone offset before parsing)
df['timestamp'] = df['timestamp'].str.replace(r'[+-]\d{2}:\d{2}$', '', regex=True).str.strip()
df['datetime'] = pd.to_datetime(df['timestamp'], format='%Y-%m-%d %H:%M:%S')
df['status'] = df['status'].astype(int)
df['size'] = df['size'].astype(int)
df['response_time'] = df['response_time'].astype(int)

print(f"Total log entries: {len(df)}")
print(f"Time range: {df['datetime'].min()} → {df['datetime'].max()}")

# ─────────────────────────────────────────────
# 2. AGGREGATE REQUESTS PER MINUTE
# ─────────────────────────────────────────────
df['minute'] = df['datetime'].dt.floor('min')
per_minute = df.groupby('minute').agg(
    request_count=('ip', 'count'),
    unique_ips=('ip', 'nunique'),
    error_count=('status', lambda x: (x >= 400).sum()),
    avg_response_time=('response_time', 'mean')
).reset_index()

per_minute['minute_index'] = range(len(per_minute))
per_minute['error_rate'] = per_minute['error_count'] / per_minute['request_count']

print(f"\nPer-minute stats:")
print(per_minute['request_count'].describe())

# ─────────────────────────────────────────────
# 3. REGRESSION ANALYSIS
# ─────────────────────────────────────────────
X = per_minute['minute_index'].values.reshape(-1, 1)
y = per_minute['request_count'].values

# Linear regression (baseline)
lr = LinearRegression()
lr.fit(X, y)
y_pred_linear = lr.predict(X)
residuals = y - y_pred_linear

# Compute z-scores of residuals
z_scores = np.abs(stats.zscore(residuals))

# Polynomial regression (degree 3) for better baseline
poly = PolynomialFeatures(degree=3)
X_poly = poly.fit_transform(X)
lr_poly = LinearRegression()
lr_poly.fit(X_poly, y)
y_pred_poly = lr_poly.predict(X_poly)
residuals_poly = y - y_pred_poly
z_scores_poly = np.abs(stats.zscore(residuals_poly))

# Dynamic threshold: mean + 2.5 * std
threshold_linear = residuals.mean() + 2.5 * residuals.std()
threshold_poly = residuals_poly.mean() + 2.5 * residuals_poly.std()

# IQR-based outlier detection (additional method)
Q1 = np.percentile(y, 25)
Q3 = np.percentile(y, 75)
IQR = Q3 - Q1
upper_bound = Q3 + 1.5 * IQR

# Combine signals: both polynomial residual anomaly AND above IQR bound
anomaly_mask = (residuals_poly > threshold_poly) & (y > upper_bound)
per_minute['is_anomaly'] = anomaly_mask
per_minute['z_score'] = z_scores_poly
per_minute['residual'] = residuals_poly

print(f"\nAnomaly windows detected: {anomaly_mask.sum()}")
print(f"\nAnomaly minutes:")
print(per_minute[anomaly_mask][['minute', 'request_count', 'unique_ips', 'z_score']].to_string())

# ─────────────────────────────────────────────
# 4. IDENTIFY ATTACK INTERVALS
# ─────────────────────────────────────────────
anomaly_times = per_minute[anomaly_mask]['minute'].tolist()

# Group consecutive anomaly windows into intervals
attack_intervals = []
if anomaly_times:
    start = anomaly_times[0]
    end = anomaly_times[0]
    for t in anomaly_times[1:]:
        if (t - end).seconds <= 120:  # allow 2-minute gap
            end = t
        else:
            attack_intervals.append((start, end + pd.Timedelta(minutes=1)))
            start = t
            end = t
    attack_intervals.append((start, end + pd.Timedelta(minutes=1)))

print(f"\n{'='*60}")
print("DETECTED DDoS ATTACK INTERVALS:")
for i, (s, e) in enumerate(attack_intervals, 1):
    print(f"  Attack {i}: {s} → {e}")
print('='*60)

# ─────────────────────────────────────────────
# 5. VISUALIZATIONS
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(16, 20))
fig.patch.set_facecolor('#0d1117')
gs = GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.35)

COLORS = {
    'normal': '#58a6ff',
    'attack': '#f85149',
    'regression': '#3fb950',
    'poly': '#d2a8ff',
    'background': '#0d1117',
    'panel': '#161b22',
    'text': '#c9d1d9',
    'grid': '#21262d',
    'iqr_bound': '#ffa657',
}

def style_ax(ax, title):
    ax.set_facecolor(COLORS['panel'])
    ax.tick_params(colors=COLORS['text'], labelsize=8)
    ax.spines[['top','right','left','bottom']].set_color(COLORS['grid'])
    ax.title.set_color(COLORS['text'])
    ax.xaxis.label.set_color(COLORS['text'])
    ax.yaxis.label.set_color(COLORS['text'])
    ax.set_title(title, fontsize=10, fontweight='bold', pad=8)
    ax.grid(True, color=COLORS['grid'], linewidth=0.5, alpha=0.7)


# ── Plot 1: Requests per minute + attack zones ──────────────────
ax1 = fig.add_subplot(gs[0, :])
times = per_minute['minute']
counts = per_minute['request_count']

ax1.fill_between(times, counts, alpha=0.25, color=COLORS['normal'])
ax1.plot(times, counts, color=COLORS['normal'], linewidth=1.2, label='Requests/min')
ax1.plot(times, y_pred_poly, color=COLORS['poly'], linewidth=2.2,
         linestyle='--', label='Poly regression (deg 3)')
ax1.axhline(upper_bound, color=COLORS['iqr_bound'], linewidth=1.5,
            linestyle=':', label=f'IQR upper bound ({upper_bound:.0f})')

for s, e in attack_intervals:
    ax1.axvspan(s, e, color=COLORS['attack'], alpha=0.25, zorder=2)
    ax1.annotate('⚠ DDoS', xy=(s, counts.max()*0.92),
                 fontsize=8, color=COLORS['attack'], fontweight='bold')

# Mark anomaly points
ax1.scatter(times[anomaly_mask], counts[anomaly_mask],
            color=COLORS['attack'], zorder=5, s=40, label='Anomaly minutes')

style_ax(ax1, 'Request Rate Over Time with DDoS Attack Intervals')
ax1.set_xlabel('Time')
ax1.set_ylabel('Requests per Minute')
ax1.legend(fontsize=8, facecolor=COLORS['panel'], labelcolor=COLORS['text'])


# ── Plot 2: Residuals ────────────────────────────────────────────
ax2 = fig.add_subplot(gs[1, 0])
ax2.bar(range(len(residuals_poly)), residuals_poly,
        color=[COLORS['attack'] if a else COLORS['normal'] for a in anomaly_mask],
        width=0.8, alpha=0.85)
ax2.axhline(threshold_poly, color=COLORS['iqr_bound'], linewidth=1.5,
            linestyle='--', label=f'Threshold (+2.5σ)')
ax2.axhline(0, color=COLORS['text'], linewidth=0.8, alpha=0.4)
style_ax(ax2, 'Regression Residuals (Anomalies in Red)')
ax2.set_xlabel('Minute Index')
ax2.set_ylabel('Residual (actual − predicted)')
ax2.legend(fontsize=8, facecolor=COLORS['panel'], labelcolor=COLORS['text'])


# ── Plot 3: Z-scores ─────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 1])
ax3.plot(z_scores_poly, color=COLORS['normal'], linewidth=1.2, alpha=0.8)
ax3.axhline(2.5, color=COLORS['attack'], linewidth=1.5, linestyle='--', label='Z=2.5 threshold')
ax3.fill_between(range(len(z_scores_poly)),
                 z_scores_poly, 2.5,
                 where=z_scores_poly > 2.5,
                 color=COLORS['attack'], alpha=0.4, label='Above threshold')
style_ax(ax3, 'Z-Scores of Residuals')
ax3.set_xlabel('Minute Index')
ax3.set_ylabel('|Z-score|')
ax3.legend(fontsize=8, facecolor=COLORS['panel'], labelcolor=COLORS['text'])


# ── Plot 4: Unique IPs per minute ────────────────────────────────
ax4 = fig.add_subplot(gs[2, 0])
ax4.plot(times, per_minute['unique_ips'],
         color='#56d364', linewidth=1.3, label='Unique IPs')
for s, e in attack_intervals:
    ax4.axvspan(s, e, color=COLORS['attack'], alpha=0.2)
style_ax(ax4, 'Unique Source IPs per Minute')
ax4.set_xlabel('Time')
ax4.set_ylabel('Unique IPs')


# ── Plot 5: Error rate ───────────────────────────────────────────
ax5 = fig.add_subplot(gs[2, 1])
ax5.plot(times, per_minute['error_rate'] * 100,
         color='#ffa657', linewidth=1.3, label='Error Rate %')
for s, e in attack_intervals:
    ax5.axvspan(s, e, color=COLORS['attack'], alpha=0.2)
style_ax(ax5, 'HTTP Error Rate (4xx+5xx) per Minute')
ax5.set_xlabel('Time')
ax5.set_ylabel('Error Rate (%)')


# ── Plot 6: Response time ────────────────────────────────────────
ax6 = fig.add_subplot(gs[3, 0])
ax6.plot(times, per_minute['avg_response_time'],
         color='#79c0ff', linewidth=1.2)
for s, e in attack_intervals:
    ax6.axvspan(s, e, color=COLORS['attack'], alpha=0.2)
style_ax(ax6, 'Average Response Time per Minute (ms)')
ax6.set_xlabel('Time')
ax6.set_ylabel('Avg Response Time (ms)')


# ── Plot 7: Linear regression scatter ───────────────────────────
ax7 = fig.add_subplot(gs[3, 1])
colors_scatter = [COLORS['attack'] if a else COLORS['normal'] for a in anomaly_mask]
ax7.scatter(per_minute['minute_index'], y, c=colors_scatter, s=18, alpha=0.7)
ax7.plot(per_minute['minute_index'], y_pred_linear,
         color=COLORS['regression'], linewidth=2, label='Linear fit')
ax7.plot(per_minute['minute_index'], y_pred_poly,
         color=COLORS['poly'], linewidth=2, linestyle='--', label='Poly fit (deg 3)')
style_ax(ax7, 'Request Count vs. Time — Regression Fit')
ax7.set_xlabel('Minute Index')
ax7.set_ylabel('Requests per Minute')
ax7.legend(fontsize=8, facecolor=COLORS['panel'], labelcolor=COLORS['text'])


# ── Title ────────────────────────────────────────────────────────
fig.suptitle('DDoS Attack Detection via Regression Analysis\n'
             'a_dolidze25_51892_server.log  |  2024-03-22',
             fontsize=14, fontweight='bold',
             color=COLORS['text'], y=0.98)

plt.savefig('ddos_analysis.png', dpi=150,
            bbox_inches='tight', facecolor=COLORS['background'])
print("\nPlot saved: ddos_analysis.png")


# ─────────────────────────────────────────────
# 6. PRINT SUMMARY STATISTICS
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("SUMMARY STATISTICS")
print("="*60)
print(f"Log period      : {df['datetime'].min()} — {df['datetime'].max()}")
print(f"Total requests  : {len(df):,}")
print(f"Normal avg req/min : {per_minute[~anomaly_mask]['request_count'].mean():.1f}")
print(f"Attack avg req/min : {per_minute[anomaly_mask]['request_count'].mean():.1f}")
print(f"Peak req/min    : {per_minute['request_count'].max()}")
print(f"Linear slope    : {lr.coef_[0]:.4f} req/min²")
print(f"Poly R²         : {1 - np.sum(residuals_poly**2)/np.sum((y - y.mean())**2):.4f}")
print(f"Threshold (+2.5σ): {threshold_poly:.2f}")

# Save stats for the report
stats_dict = {
    'total_requests': len(df),
    'normal_mean': per_minute[~anomaly_mask]['request_count'].mean(),
    'attack_mean': per_minute[anomaly_mask]['request_count'].mean() if anomaly_mask.sum() > 0 else 0,
    'peak': per_minute['request_count'].max(),
    'linear_slope': lr.coef_[0],
    'poly_r2': 1 - np.sum(residuals_poly**2)/np.sum((y - y.mean())**2),
    'threshold': threshold_poly,
    'attack_intervals': [(str(s), str(e)) for s, e in attack_intervals],
}
import json
with open('stats.json', 'w') as f:
    json.dump(stats_dict, f, indent=2, default=str)

print("\nStats saved to stats.json")
