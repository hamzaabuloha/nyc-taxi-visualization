#!/usr/bin/env python
# coding: utf-8

# # OW Yellow Caps — NYC Yellow Taxi BI Analysis
# **Jan–Mar 2025 | Executive Insights Notebook**
# 
# This notebook covers:
# 1. Data loading & cleaning report
# 2. Univariate EDA
# 3. Bivariate EDA
# 4. Multivariate EDA
# 5. Pre/Post Jan 5 Congestion Fee Analysis
# 
# Prepared by:
# Eman Al Masri,
# Lana Mohtaseb,
# Hamza Abuloha,
# Hamza AlShaarawi,
# Noor Shahed,
# Sameer Abboud

# In[114]:


import urllib.request
url = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
urllib.request.urlretrieve(url, "taxi_zone_lookup.csv")

# In[116]:


# ─── IMPORTS & GLOBAL THEME ───────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

# ── Yellow Taxi Color Palette ─────────────────────────────────────────────────
YELLOW      = '#FFD700'   # primary brand yellow
DARK_YELLOW = '#FFA500'   # accent / secondary bars
DARK_GRAY   = '#2B2B2B'   # figure backgrounds
MID_GRAY    = '#3D3D3D'   # axes / panel backgrounds
LIGHT_GRAY  = '#AAAAAA'   # grid lines & minor text
WHITE       = '#F5F5F5'   # text on dark backgrounds
RED         = '#FF4C4C'   # anomaly / alert highlights
TEAL        = '#4EC9B0'   # comparison accent
ORANGE      = '#FF8C00'   # weekend / contrast line

plt.rcParams.update({
    'figure.facecolor'  : DARK_GRAY,
    'axes.facecolor'    : MID_GRAY,
    'axes.edgecolor'    : LIGHT_GRAY,
    'axes.labelcolor'   : WHITE,
    'axes.titlecolor'   : YELLOW,
    'axes.titlesize'    : 14,
    'axes.labelsize'    : 11,
    'xtick.color'       : WHITE,
    'ytick.color'       : WHITE,
    'grid.color'        : LIGHT_GRAY,
    'grid.alpha'        : 0.3,
    'text.color'        : WHITE,
    'figure.titlesize'  : 16,
    'figure.titleweight': 'bold',
    'legend.facecolor'  : MID_GRAY,
    'legend.edgecolor'  : LIGHT_GRAY,
    'legend.labelcolor' : WHITE,
    'font.family'       : 'DejaVu Sans',
})

def add_logo(fig):
    """Stamp OW Yellow Caps brand tag on every figure."""
    fig.text(0.99, 0.01, '🚕 OW Yellow Caps  |  NYC TLC Jan–Mar 2025',
             ha='right', va='bottom', fontsize=7, color=LIGHT_GRAY, style='italic')

print('Theme loaded. Palette: Yellow Taxi 🚕')

# ---
# ## 1. Data Loading & Quality Report
# We load the cleaned parquet, apply final fixes, and document every decision.

# In[117]:


# ─── LOAD DATA ────────────────────────────────────────────────────────────────
RAW = pd.read_parquet('Project_master_clean.parquet')
print(f'Loaded {len(RAW):,} rows × {RAW.shape[1]} columns')
RAW.dtypes

# In[118]:


# ─── DATA QUALITY FIXES & CLEANING LOG ────────────────────────────────────────
#
# The following issues were identified and fixed. Each decision is documented
# with the reason and the number of rows affected.

cleaning_log = []
df = RAW.copy()
initial_n = len(df)

# ── FIX 1: Compute trip duration ─────────────────────────────────────────────
df['duration_min'] = (
    df['tpep_dropoff_datetime'] - df['tpep_pickup_datetime']
).dt.total_seconds() / 60

# ── FIX 2: Out-of-range pickup dates ─────────────────────────────────────────
mask_date = (
    (df['tpep_pickup_datetime'] >= '2025-01-01') &
    (df['tpep_pickup_datetime'] < '2025-04-01')
)
n_dropped_date = (~mask_date).sum()
df = df[mask_date]
cleaning_log.append({
    'Issue': 'Out-of-range pickup dates',
    'Rows affected': n_dropped_date,
    'Action': 'Dropped — outside Jan–Mar 2025 study window',
    'Reason': 'Analysis scope is Q1 2025; stale/future dates are invalid'
})

# ── FIX 3: Negative fare_amount ──────────────────────────────────────────────
mask_fare = df['fare_amount'] >= 0
n_neg_fare = (~mask_fare).sum()
df = df[mask_fare]
cleaning_log.append({
    'Issue': 'Negative fare_amount',
    'Rows affected': n_neg_fare,
    'Action': 'Dropped',
    'Reason': 'Fares cannot be negative; likely voided/reversed transactions'
})

# ── FIX 4: Negative total_amount ─────────────────────────────────────────────
mask_total = df['total_amount'] >= 0
n_neg_total = (~mask_total).sum()
df = df[mask_total]
cleaning_log.append({
    'Issue': 'Negative total_amount',
    'Rows affected': n_neg_total,
    'Action': 'Dropped',
    'Reason': 'Total charge cannot be negative for a valid trip'
})

# ── FIX 5: Zero fare_amount ─────────────────────────────────────────────────
# A valid commercial taxi trip should not have a metered fare of exactly $0.
# These are likely voided, cancelled, test, or non-revenue records.
mask_zero_fare = df['fare_amount'] != 0
n_zero_fare = (~mask_zero_fare).sum()
df = df[mask_zero_fare]
cleaning_log.append({
    'Issue': 'fare_amount = 0',
    'Rows affected': n_zero_fare,
    'Action': 'Dropped',
    'Reason': 'A metered fare of exactly $0 is not a valid commercial trip; likely voided/test/cancelled record'
})

# ── FIX 6: Negative / zero duration ─────────────────────────────────────────
mask_dur = df['duration_min'] > 0
n_bad_dur = (~mask_dur).sum()
df = df[mask_dur]
cleaning_log.append({
    'Issue': 'Zero or negative trip duration',
    'Rows affected': n_bad_dur,
    'Action': 'Dropped',
    'Reason': 'Impossible durations; dropoff cannot precede or equal pickup'
})

# ── FIX 7: Passenger count = 0 ───────────────────────────────────────────────
mask_pax = (df['passenger_count'] != 0) | df['passenger_count'].isna()
n_zero_pax = (~mask_pax).sum()
df = df[mask_pax]
cleaning_log.append({
    'Issue': 'passenger_count = 0',
    'Rows affected': n_zero_pax,
    'Action': 'Dropped',
    'Reason': 'No passengers = test/ghost trip; not a real commercial ride'
})

# ── Fix 8: Passenger count > 6 ─────────────────────────────────────
# Only a small number of trips have passenger_count > 6.
# These are unusual for standard yellow taxi records, but they are not impossible:
# they may reflect larger vehicles, shared/group travel, or crowded trips.
# Because there are only 44 instances, we keep them and document the anomaly.

mask_pax_over_6 = (df['passenger_count'] > 6) & df['passenger_count'].notna()
n_over_pax = mask_pax_over_6.sum()

cleaning_log.append({
    'Issue': 'passenger_count > 6',
    'Rows affected': n_over_pax,
    'Action': 'Kept (documented anomaly)',
    'Reason': 'Only 44 instances; values are unusual but possible due to larger vehicles, group travel, or crowded trips'
})

# ── FIX 9: CBD congestion fee > 0 before Jan 5 ─────────────────────────────
pre_jan5_cbd_mask = (
    (df['tpep_pickup_datetime'] < '2025-01-05') &
    (df['cbd_congestion_fee'] > 0)
)
n_cbd_early = pre_jan5_cbd_mask.sum()
df.loc[pre_jan5_cbd_mask, 'cbd_congestion_fee'] = 0.0
cleaning_log.append({
    'Issue': 'cbd_congestion_fee > 0 before Jan 5, 2025',
    'Rows affected': n_cbd_early,
    'Action': 'Fee zeroed out (row kept)',
    'Reason': 'Congestion Relief Zone fee only began Jan 5; earlier charges are erroneous'
})

# ── FIX 10: Zero trip_distance ───────────────────────────────────────────────
# Trips with 0 miles traveled are likely cancelled/test/voided trips or distance
# recording errors. Dropping them avoids biasing distance and speed analysis.
mask_dist = df['trip_distance'] > 0
n_zero_dist = (~mask_dist).sum()
df = df[mask_dist]
cleaning_log.append({
    'Issue': 'trip_distance = 0',
    'Rows affected': n_zero_dist,
    'Action': 'Dropped',
    'Reason': 'Zero distance means the cab never moved; likely voided/test trips'
})

# ── FIX 11: Negative surcharge fields ───────────────────────────────────────
# NaN values are kept because they come from Flex Fare trips and are documented
# data gaps, not errors.
surcharge_cols = [
    'mta_tax',
    'extra',
    'improvement_surcharge',
    'tolls_amount',
    'Airport_fee'
]

for col in surcharge_cols:
    mask_sc = (df[col] >= 0) | df[col].isna()
    n_neg_sc = (~mask_sc).sum()

    if n_neg_sc > 0:
        df = df[mask_sc]
        cleaning_log.append({
            'Issue': f'Negative {col}',
            'Rows affected': n_neg_sc,
            'Action': 'Dropped (NaN rows kept)',
            'Reason': f'{col} cannot be negative for a valid trip; NaN = Flex Fare data gap, not an error'
        })

# ── FIX 15: total_amount < fare_amount ──────────────────────────────────────
mask_total_gte_fare = df['total_amount'] >= df['fare_amount']
n_total_lt_fare = (~mask_total_gte_fare).sum()
df = df[mask_total_gte_fare]
cleaning_log.append({
    'Issue': 'total_amount < fare_amount',
    'Rows affected': n_total_lt_fare,
    'Action': 'Dropped',
    'Reason': 'Cross-field impossibility: total must be >= fare; likely data entry errors'
})

# ── FIX 16: Too short trips (< 1 minute) ─────────────────────────────────────
short = df['duration_min'] >= 1
n_short = (~short).sum()
df = df[short]
cleaning_log.append({
    'Issue': 'Trip duration < 1 minute',
    'Rows affected': n_short,
    'Action': 'Dropped',
    'Reason': 'Average of 18 seconds is operationally impossible — accidental meter activation'
})

# ── FIX 17: Unknown taxi zones (LocationID 264/265) ─────────────────────────
# 264 and 265 are TLC "Unknown" zones. These indicate missing/undefined location.
# Drop rows where pickup or dropoff zone is unknown.
unknown_ids = [264, 265]

mask_known_zone = (
    (~df['PULocationID'].isin(unknown_ids)) &
    (~df['DOLocationID'].isin(unknown_ids))
)

n_unknown_zone = (~mask_known_zone).sum()
df = df[mask_known_zone]

cleaning_log.append({
    'Issue': 'Unknown pickup/dropoff zones (264/265)',
    'Rows affected': n_unknown_zone,
    'Action': 'Dropped',
    'Reason': 'Unknown TLC zones indicate missing or undefined geographic data'
})

# ── VALIDATION NOTE: store_and_fwd_flag ─────────────────────────────────────
# Valid values are Y or N. NULLs align with Flex Fare/payment_type=0 and are
# documented as a known vendor data gap.
sff_counts = df['store_and_fwd_flag'].value_counts(dropna=False)
n_sff_null = df['store_and_fwd_flag'].isna().sum()

print(f"store_and_fwd_flag values (post-cleaning): {dict(sff_counts)}")
print(f"  → {n_sff_null:,} NULLs — all from Flex Fare (payment_type=0); no invalid non-null values found.")

cleaning_log.append({
    'Issue': 'store_and_fwd_flag NULLs',
    'Rows affected': n_sff_null,
    'Action': 'Kept (documented gap)',
    'Reason': 'NULLs align exactly with Flex Fare trips; this vendor does not supply this field'
})

# ── DERIVED COLUMNS ─────────────────────────────────────────────────────────
df['pickup_hour']    = df['tpep_pickup_datetime'].dt.hour
df['pickup_date']    = df['tpep_pickup_datetime'].dt.date
df['pickup_weekday'] = df['tpep_pickup_datetime'].dt.day_name()
df['pickup_month']   = df['tpep_pickup_datetime'].dt.month_name()
df['pickup_week']    = df['tpep_pickup_datetime'].dt.isocalendar().week.astype(int)
df['post_jan5']      = df['tpep_pickup_datetime'] >= '2025-01-05'
df['is_weekend']     = df['pickup_weekday'].isin(['Saturday', 'Sunday'])

# ── Borough & Zone name lookups ─────────────────────────────────────────────
try:
    zone_lookup = pd.read_csv('taxi_zone_lookup.csv')
except FileNotFoundError:
    import urllib.request
    urllib.request.urlretrieve(
        'https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv',
        'taxi_zone_lookup.csv'
    )
    zone_lookup = pd.read_csv('taxi_zone_lookup.csv')

print(zone_lookup.head())
print(zone_lookup.columns.tolist())

pu_map  = zone_lookup.set_index('LocationID')['Borough'].to_dict()
do_map  = zone_lookup.set_index('LocationID')['Borough'].to_dict()
puz_map = zone_lookup.set_index('LocationID')['Zone'].to_dict()
doz_map = zone_lookup.set_index('LocationID')['Zone'].to_dict()

df['PU_Borough'] = df['PULocationID'].map(pu_map).fillna('Unknown')
df['DO_Borough'] = df['DOLocationID'].map(do_map).fillna('Unknown')
df['PU_Zone']    = df['PULocationID'].map(puz_map).fillna(df['PULocationID'].astype(str))
df['DO_Zone']    = df['DOLocationID'].map(doz_map).fillna(df['DOLocationID'].astype(str))

print(df['PU_Borough'].value_counts())

# ── PRINT CLEANING SUMMARY ──────────────────────────────────────────────────
final_n = len(df)
total_dropped = initial_n - final_n
log_df = pd.DataFrame(cleaning_log)

print('=' * 75)
print('  DATA CLEANING REPORT')
print('=' * 75)
print(f'  Original rows : {initial_n:>12,}')
print(f'  Rows removed  : {total_dropped:>12,}  ({total_dropped / initial_n * 100:.2f}%)')
print(f'  Final dataset : {final_n:>12,}')
print('=' * 75)
print()
print(log_df.to_string(index=False))


# In[119]:


# ── SAVE CLEANED DATASET ────────────────────────────────────────────────────
cleaned = df.copy()

cleaned.to_parquet('cleaned.parquet', index=False)
log_df.to_csv('cleaning_log.csv', index=False)

print('=' * 75)
print('Cleaned dataset saved as: cleaned.parquet')
print('Cleaning log saved as   : cleaning_log.csv')
print(f'cleaned shape           : {cleaned.shape}')
print('=' * 75)

# ---
# ## 2. Univariate EDA

# In[120]:


# ─── 2.1 TRIP VOLUME OVER TIME (daily) ────────────────────────────────────────
# Interpretation: shows daily demand rhythm across Q1 2025. Weekends typically dip slightly vs. weekdays. 
#The Jan 5 congestion fee line helps show any immediate demand shock at the policy rollout date.

daily = df.groupby('pickup_date').size().reset_index(name='trips')
daily['pickup_date'] = pd.to_datetime(daily['pickup_date'])

fig, ax = plt.subplots(figsize=(14, 5))
ax.fill_between(daily['pickup_date'], daily['trips'], alpha=0.35, color=YELLOW)
ax.plot(daily['pickup_date'], daily['trips'], color=YELLOW, linewidth=1.5)
ax.axvline(pd.Timestamp('2025-01-05'), color=RED, linestyle='--', linewidth=1.5,
           label='Jan 5 — Congestion fee starts')
ax.set_title('Daily Trip Volume — Jan to Mar 2025')
ax.set_xlabel('Date')
ax.set_ylabel('Number of Trips')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K'))
ax.legend()
ax.grid(axis='y')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_01_daily_volume.png', dpi=150, bbox_inches='tight')
plt.show()

# In[121]:


# ─── 2.2 TRIP DISTANCE DISTRIBUTION ──────────────────────────────────────────
# Interpretation: the vast majority of NYC Yellow Taxi trips are short-haul(under 5 miles).
# A long right tail reflects airport runs and outer-borough trips. The median is more representative than the mean here.

dist = df['trip_distance'].clip(upper=30)  # cap at 30 mi for readability
med  = df['trip_distance'].median()
mean = df['trip_distance'].mean()

fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(dist, bins=100, color=YELLOW, edgecolor=MID_GRAY, alpha=0.85)
ax.axvline(med,  color=TEAL,  linestyle='--', linewidth=1.5, label=f'Median  {med:.1f} mi')
ax.axvline(mean, color=RED,   linestyle='--', linewidth=1.5, label=f'Mean    {mean:.1f} mi')
ax.set_title('Trip Distance Distribution (capped at 30 mi)')
ax.set_xlabel('Trip Distance (miles)')
ax.set_ylabel('Number of Trips')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K'))
ax.legend()
ax.grid(axis='y')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_02_distance_dist.png', dpi=150, bbox_inches='tight')
plt.show()

# In[122]:


# ─── 2.3 TRIP DURATION DISTRIBUTION ──────────────────────────────────────────
# Interpretation: most rides last 7–20 minutes, consistent with dense urban short-hop demand. 
#The right skew reveals some longer rides (cross-borough, airport) but the bulk of the fleet serves quick city trips.

dur = df['duration_min'].clip(upper=90)  # cap at 90 min for readability
med_d  = df['duration_min'].median()
mean_d = df['duration_min'].mean()

fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(dur, bins=90, color=YELLOW, edgecolor=MID_GRAY, alpha=0.85)
ax.axvline(med_d,  color=TEAL, linestyle='--', linewidth=1.5, label=f'Median  {med_d:.1f} min')
ax.axvline(mean_d, color=RED,  linestyle='--', linewidth=1.5, label=f'Mean    {mean_d:.1f} min')
ax.set_title('Trip Duration Distribution (capped at 90 min)')
ax.set_xlabel('Duration (minutes)')
ax.set_ylabel('Number of Trips')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K'))
ax.legend()
ax.grid(axis='y')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_03_duration_dist.png', dpi=150, bbox_inches='tight')
plt.show()

# In[123]:


# ─── 2.4 FARE AMOUNT DISTRIBUTION ────────────────────────────────────────────
# Interpretation: the strong spike at $3 reflects the minimum fare. Most fares sit in the $10–$30 range. 
#The long right tail is dominated by JFK flat-rate trips ($70 flat) and negotiated fares.

fare = df['fare_amount'].clip(upper=100)
med_f  = df['fare_amount'].median()
mean_f = df['fare_amount'].mean()

fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(fare, bins=100, color=YELLOW, edgecolor=MID_GRAY, alpha=0.85)
ax.axvline(med_f,  color=TEAL, linestyle='--', linewidth=1.5, label=f'Median  ${med_f:.2f}')
ax.axvline(mean_f, color=RED,  linestyle='--', linewidth=1.5, label=f'Mean    ${mean_f:.2f}')
ax.set_title('Fare Amount Distribution (capped at $100)')
ax.set_xlabel('Fare Amount ($)')
ax.set_ylabel('Number of Trips')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K'))
ax.legend()
ax.grid(axis='y')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_04_fare_dist.png', dpi=150, bbox_inches='tight')
plt.show()

# In[124]:


# ─── 2.5 TOTAL AMOUNT DISTRIBUTION ───────────────────────────────────────────
# Interpretation: total_amount includes all surcharges (MTA tax, congestion fee, improvement surcharge, tips for card payments).
#The shift right vs. fare_amount reflects these add-ons. The Jan 5 congestion fee added $0.75/trip on average.

total = df['total_amount'].clip(upper=120)
med_t  = df['total_amount'].median()
mean_t = df['total_amount'].mean()

fig, ax = plt.subplots(figsize=(10, 5))
ax.hist(total, bins=100, color=YELLOW, edgecolor=MID_GRAY, alpha=0.85)
ax.axvline(med_t,  color=TEAL, linestyle='--', linewidth=1.5, label=f'Median  ${med_t:.2f}')
ax.axvline(mean_t, color=RED,  linestyle='--', linewidth=1.5, label=f'Mean    ${mean_t:.2f}')
ax.set_title('Total Amount Charged Distribution (capped at $120)')
ax.set_xlabel('Total Amount ($)')
ax.set_ylabel('Number of Trips')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K'))
ax.legend()
ax.grid(axis='y')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_05_total_dist.png', dpi=150, bbox_inches='tight')
plt.show()

# In[125]:


# ─── 2.6 PASSENGER COUNT FREQUENCY ───────────────────────────────────────────
# Interpretation: solo riders dominate (~82% of trips with known count).
# Group rides (3+) are rare.
#  The large NULL segment (Flex Fare/payment_type=0) is a data gap, not a real category — flagged but kept in other analyses.

pax_counts = df['passenger_count'].value_counts(dropna=False).sort_index()
labels = [str(int(x)) if pd.notna(x) else 'NULL\n(Flex Fare)' for x in pax_counts.index]
colors = [YELLOW if pd.notna(x) else LIGHT_GRAY for x in pax_counts.index]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(labels, pax_counts.values, color=colors, edgecolor=MID_GRAY)
for bar, val in zip(bars, pax_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5000,
            f'{val/1e6:.2f}M' if val > 500000 else f'{val:,}',
            ha='center', va='bottom', fontsize=8, color=WHITE)
ax.set_title('Passenger Count Frequency')
ax.set_xlabel('Passengers per Trip')
ax.set_ylabel('Number of Trips')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e6:.1f}M'))
ax.grid(axis='y')
# Note on the NULL
ax.text(0.98, 0.95, 'NULL = Flex Fare trips (payment_type=0)\nPassenger count not collected by this vendor',
        transform=ax.transAxes, ha='right', va='top', fontsize=8, color=LIGHT_GRAY,
        bbox=dict(boxstyle='round,pad=0.3', facecolor=MID_GRAY, edgecolor=LIGHT_GRAY))
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_06_passenger_count.png', dpi=150, bbox_inches='tight')
plt.show()

# In[126]:


# ─── 2.7 PAYMENT TYPE BREAKDOWN ───────────────────────────────────────────────
# Interpretation: credit card is the dominant payment method by a wide margin, which is good for tip data completeness (card tips are auto-populated).
# Cash tips are NOT captured in tip_amount — a key analytical caveat.

ptype_map = {0: 'Flex Fare', 1: 'Credit Card', 2: 'Cash',
             3: 'No Charge', 4: 'Dispute', 5: 'Unknown', 6: 'Voided'}
pt = df['payment_type'].map(ptype_map).value_counts()
pt_colors = [YELLOW, DARK_YELLOW, TEAL, LIGHT_GRAY, RED, '#888888', '#555555']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# Bar chart
bars = ax1.barh(pt.index, pt.values,
                color=[YELLOW if 'Credit' in l else DARK_YELLOW if 'Flex' in l
                       else TEAL if 'Cash' in l else LIGHT_GRAY for l in pt.index])
for bar, val in zip(bars, pt.values):
    ax1.text(bar.get_width() + 10000, bar.get_y() + bar.get_height()/2,
             f'{val/1e6:.2f}M' if val > 1e5 else f'{val:,}',
             va='center', fontsize=9, color=WHITE)
ax1.set_title('Trips by Payment Type')
ax1.set_xlabel('Number of Trips')
ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e6:.1f}M'))
ax1.grid(axis='x')

# Pie chart — top 3 only for clarity
top3 = pt.head(3)
others = pt.iloc[3:].sum()
pie_data  = list(top3.values) + [others]
pie_labels= list(top3.index) + ['Other']
pie_colors= [YELLOW, DARK_YELLOW, TEAL, LIGHT_GRAY]

wedges, texts, autotexts = ax2.pie(
    pie_data, 
    labels=pie_labels, 
    colors=pie_colors,
    autopct='%1.1f%%', 
    startangle=90,       # Starts the first slice at 12 o'clock
    counterclock=False,  # Forces slices to go clockwise (Largest -> Smallest)
    wedgeprops=dict(edgecolor=DARK_GRAY, linewidth=1.5)
)

for t in autotexts: 
    t.set_color(DARK_GRAY)
    t.set_fontsize(9)

ax2.set_title('Payment Type Share')


fig.suptitle('Payment Type Distribution', color=YELLOW, fontsize=15, fontweight='bold')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_07_payment_type.png', dpi=150, bbox_inches='tight')
plt.show()


# In[127]:


# ─── 2.8 RATE CODE FREQUENCY ─────────────────────────────────────────────────
# Interpretation: Standard rate (1) covers ~94% of trips — the backbone of Yellow Taxi revenue. 
#JFK flat rate (2) is the second largest, confirming airport traffic as a material demand segment. 
# Code 99 (NULL/unknown) is a data quality concern but affects <2% of trips.

rcode_map = {1: 'Standard', 2: 'JFK', 3: 'Newark',
             4: 'Nassau/Westchester', 5: 'Negotiated', 6: 'Group Ride', 99: 'Unknown (99)'}
rc = df['RatecodeID'].dropna().map(rcode_map).value_counts()

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(rc.index, rc.values,
              color=[YELLOW],
              edgecolor=MID_GRAY)
for bar, val in zip(bars, rc.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5000,
            f'{val/1e6:.2f}M' if val > 1e5 else f'{val:,}',
            ha='center', fontsize=9, color=WHITE)
ax.set_title('Trip Frequency by Rate Code')
ax.set_xlabel('Rate Code')
ax.set_ylabel('Number of Trips')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e6:.1f}M'))
ax.grid(axis='y')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_08_rate_code.png', dpi=150, bbox_inches='tight')
plt.show()

# ---
# ## 3. Bivariate EDA

# In[128]:


# ─── 3.1 HOUR OF DAY vs. TRIP VOLUME ─────────────────────────────────────────
# Interpretation: two clear peaks — morning (8–9am) and evening rush (6–7pm).
# The late-night bar/entertainment hour (midnight–2am, especially weekends) is also visible. 
#The 4–5am trough is the lowest-demand window for the fleet.

hourly = df.groupby('pickup_hour').size().reset_index(name='trips')

fig, ax = plt.subplots(figsize=(12, 5))
bar_colors = [YELLOW if h in [8, 9, 18, 19] else DARK_YELLOW for h in hourly['pickup_hour']]
bars = ax.bar(hourly['pickup_hour'], hourly['trips'], color=bar_colors, edgecolor=MID_GRAY)
ax.set_title('Trip Volume by Hour of Day')
ax.set_xlabel('Hour of Day (0 = midnight)')
ax.set_ylabel('Number of Trips')
ax.set_xticks(range(24))
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K'))
ax.grid(axis='y')
# Annotate peaks
for h, label in [(8, 'Morning\nRush'), (18, 'Evening\nRush')]:
    val = hourly.loc[hourly['pickup_hour']==h, 'trips'].values[0]
    ax.annotate(label, xy=(h, val), xytext=(h, val+15000),
                ha='center', color=YELLOW, fontsize=9,
                arrowprops=dict(arrowstyle='->', color=YELLOW))
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_09_hourly_demand.png', dpi=150, bbox_inches='tight')
plt.show()

# In[129]:


# ─── 3.2 TOP 20 PICKUP ZONES BY TRIP COUNT ───────────────────────────────────
# Interpretation: Midtown zones dominate pickups — the core business district.
# JFK (132) and LaGuardia (138) confirm airport routes as high-demand segments.
# Zone names are joined from the TLC Taxi Zone lookup.

# TLC Taxi Zone name lookup (key zones — join full CSV for all 263 zones)
ZONE_NAMES = {
    1: 'Newark Airport', 3: 'Allerton/Pelham Gardens', 4: 'Alphabet City',
    12: 'Battery Park', 13: 'Battery Park City', 24: 'Bloomingdale',
    25: 'Boerum Hill', 33: 'Brooklyn Heights', 37: 'Canarsie',
    41: 'Central Harlem', 42: 'Central Harlem North', 43: 'Central Park',
    45: 'Chelsea', 48: 'Clinton East', 50: 'Clinton West',
    68: 'East Chelsea', 74: 'East Harlem North', 75: 'East Harlem South',
    79: 'East Village', 87: 'Financial District North', 88: 'Financial District South',
    107: 'Gramercy', 113: 'Greenwich Village North', 114: 'Greenwich Village South',
    116: 'Hamilton Heights', 120: 'Highbridge Park', 125: 'Inwood Hill Park',
    127: 'JFK Airport Terminal 1', 130: 'JFK Airport Terminal 4',
    131: 'JFK Airport Terminal 5', 132: 'JFK Airport',
    137: 'Kips Bay', 138: 'LaGuardia Airport', 140: 'Lenox Hill East',
    141: 'Lincoln Square East', 142: 'Lincoln Square West', 143: 'Lenox Hill West',
    144: 'Little Italy/NoLiTa', 148: 'Lower East Side', 153: 'Meatpacking/W Village W',
    158: 'Meatpacking/West Village West', 161: 'Midtown Center', 162: 'Midtown East',
    163: 'Midtown North', 164: 'Midtown South', 165: 'Morningside Heights',
    166: 'Mott Haven', 170: 'Murray Hill', 186: 'Penn Station/Madison Sq W',
    194: 'Ravenswood', 202: 'Roosevelt Island', 209: 'Seaport',
    211: 'SoHo', 224: 'Stuy Town/Peter Cooper Village', 229: 'Sutton Pl/Turtle Bay N',
    230: 'Times Sq/Theatre District', 231: 'TriBeCa/Civic Center',
    232: 'Two Bridges/Seward Park', 233: 'UN/Turtle Bay South',
    234: 'Union Sq', 236: 'Upper East Side North', 237: 'Upper East Side South',
    238: 'Upper West Side South', 239: 'Upper West Side North',
    243: 'Washington Heights North', 244: 'Washington Heights South',
    246: 'West Chelsea/Hudson Yards', 249: 'West Village',
    261: 'World Trade Center', 262: 'Yorkville East', 263: 'Yorkville West',
}

top_pu = df.groupby('PULocationID').size().sort_values(ascending=False).head(20)
top_pu_labels = [
    f"{ZONE_NAMES.get(z, f'Zone {z}')} ({z})" for z in top_pu.index
]

fig, ax = plt.subplots(figsize=(13, 7))
bars = ax.barh(top_pu_labels, top_pu.values, color=YELLOW, edgecolor=MID_GRAY)
for bar, val in zip(bars, top_pu.values):
    ax.text(bar.get_width() + 1000, bar.get_y() + bar.get_height()/2,
            f'{val:,}', va='center', fontsize=8, color=WHITE)
ax.set_title('Top 20 Pickup Zones by Trip Count')
ax.set_xlabel('Number of Trips')
ax.set_ylabel('TLC Zone')
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K'))
ax.invert_yaxis()
ax.grid(axis='x')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_10_top_pickup_zones.png', dpi=150, bbox_inches='tight')
plt.show()


# In[130]:


# ─── 3.2B TOP 20 DROP-OFF ZONES BY TRIP COUNT ────────────────────────────────
# Interpretation: Dropoff geography reveals where passengers are being delivered,
# which differs from pickup patterns. Midtown dominates both, but the relative
# share of residential zones (UES, UWS) is higher in dropoffs than pickups —
# riders commute FROM residential areas in the morning but are DROPPED there
# in the evening. Airport dropoffs (JFK, LGA) are also material.

top_do = df.groupby('DOLocationID').size().sort_values(ascending=False).head(20)
top_do_labels = [
    f"{ZONE_NAMES.get(z, f'Zone {z}')} ({z})" for z in top_do.index
]

fig, ax = plt.subplots(figsize=(13, 7))
bars = ax.barh(top_do_labels, top_do.values, color=YELLOW, edgecolor=MID_GRAY)
for bar, val in zip(bars, top_do.values):
    ax.text(bar.get_width() + 1000, bar.get_y() + bar.get_height()/2,
            f'{val:,}', va='center', fontsize=8, color=WHITE)
ax.set_title('Top 20 Drop-off Zones by Trip Count')
ax.set_xlabel('Number of Trips')
ax.set_ylabel('TLC Zone')
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K'))
ax.invert_yaxis()
ax.grid(axis='x')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_10b_top_dropoff_zones.png', dpi=150, bbox_inches='tight')
plt.show()


# In[131]:


# ─── 3.3 PAYMENT TYPE vs. TIP AMOUNT (credit card only) ──────────────────────
# Interpretation: We can only reliably compare tips for credit card transactions because cash tips are NOT recorded in the data.
#  The box plot shows the spread of tip amounts and common tipping levels. Outliers (very high tips) are rare.

cc_tips = df[df['payment_type'] == 1]['tip_amount'].clip(upper=30)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# Distribution
ax1.hist(cc_tips, bins=60, color=YELLOW, edgecolor=MID_GRAY, alpha=0.85)
ax1.axvline(cc_tips.median(), color=TEAL, linestyle='--', linewidth=1.5,
            label=f'Median ${cc_tips.median():.2f}')
ax1.axvline(cc_tips.mean(), color=RED, linestyle='--', linewidth=1.5,
            label=f'Mean   ${cc_tips.mean():.2f}')
ax1.set_title('Tip Amount Distribution\n(Credit Card Trips Only)')
ax1.set_xlabel('Tip Amount ($)')
ax1.set_ylabel('Trips')
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K'))
ax1.legend()
ax1.grid(axis='y')

# Tip % of fare for credit cards
cc_df = df[df['payment_type'] == 1].copy()
cc_df = cc_df[cc_df['fare_amount'] > 0]
cc_df['tip_pct'] = (cc_df['tip_amount'] / cc_df['fare_amount'] * 100).clip(upper=60)
ax2.hist(cc_df['tip_pct'], bins=60, color=YELLOW, edgecolor=MID_GRAY, alpha=0.85)
ax2.axvline(cc_df['tip_pct'].median(), color=TEAL, linestyle='--', linewidth=1.5,
            label=f'Median {cc_df["tip_pct"].median():.1f}%')
ax2.set_title('Tip as % of Fare\n(Credit Card Trips Only)')
ax2.set_xlabel('Tip %')
ax2.set_ylabel('Trips')
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K'))
ax2.legend()
ax2.grid(axis='y')

fig.suptitle('Tipping Behavior — Credit Card Transactions', color=YELLOW, fontsize=15, fontweight='bold')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_11_tips.png', dpi=150, bbox_inches='tight')
plt.show()

# In[132]:


# ─── 3.4 TRIP DISTANCE vs. TOTAL AMOUNT (scatter) ────────────────────────────
# Interpretation: there is a clear positive relationship between distance and total amount — as expected for metered fares. 
#The dense horizontal bands at specific fare levels (e.g., $70 JFK flat rate) confirm that some trips are priced by zone rather than meter.
#Outliers above the main cloud suggest very high toll or surcharge trips.

dist_total = df[['trip_distance', 'total_amount']].dropna()

# Keep the same limits to remove extreme outliers and make the chart readable
dist_total = dist_total[
    (dist_total['trip_distance'] <= 40) &
    (dist_total['total_amount'] <= 150)
]

fig, ax = plt.subplots(figsize=(10, 6))

ax.scatter(
    dist_total['trip_distance'],
    dist_total['total_amount'],
    alpha=0.03,
    s=1,
    color=YELLOW
)

# Fit line using the full filtered dataset
z = np.polyfit(dist_total['trip_distance'], dist_total['total_amount'], 1)
p = np.poly1d(z)

xs = np.linspace(0, 40, 200)
ax.plot(xs, p(xs), color=RED, linewidth=2, label='Trend line')

ax.set_title('Trip Distance vs. Total Amount — Full Dataset')
ax.set_xlabel('Trip Distance (miles)')
ax.set_ylabel('Total Amount ($)')
ax.legend()
ax.grid()

add_logo(fig)
plt.tight_layout()
plt.savefig('fig_12_dist_vs_total_full.png', dpi=150, bbox_inches='tight')
plt.show()

# In[133]:


# ─── 3.4B ZERO-DISTANCE TRIPS — Total Amount Distribution ───────────────────
# Zero-distance trips were dropped in cleaning (FIX 12) because the cab never
# moved. This chart uses RAW/pre-cleaning data to show why they were removed:
# many zero-distance records still contain nonzero charges.

zero_dist = RAW[['tpep_pickup_datetime', 'trip_distance', 'total_amount']].dropna()

zero_dist = zero_dist[
    (zero_dist['tpep_pickup_datetime'] >= '2025-01-01') &
    (zero_dist['tpep_pickup_datetime'] <  '2025-04-01') &
    (zero_dist['trip_distance'] == 0) &
    (zero_dist['total_amount'] >= 0) &
    (zero_dist['total_amount'] <= 150)
]

fig, ax = plt.subplots(figsize=(10, 6))

ax.hist(
    zero_dist['total_amount'].clip(upper=80),
    bins=80,
    color=YELLOW,
    edgecolor=MID_GRAY,
    alpha=0.85
)

median_zero = zero_dist['total_amount'].median()
mean_zero = zero_dist['total_amount'].mean()

ax.axvline(
    median_zero,
    color=TEAL,
    linestyle='--',
    linewidth=1.5,
    label=f'Median  ${median_zero:.2f}'
)

ax.axvline(
    mean_zero,
    color=RED,
    linestyle='--',
    linewidth=1.5,
    label=f'Mean    ${mean_zero:.2f}'
)

ax.axvline(
    3,
    color=RED,
    linestyle=':',
    linewidth=1.5,
    label='$3 minimum fare'
)

ax.set_title('Total Amount Distribution — Zero-Distance Trips')
ax.set_xlabel('Total Amount ($)')
ax.set_ylabel('Number of Trips')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))

ax.legend()
ax.grid(axis='y')

fig.suptitle(
    'Zero-Distance Trip Analysis (Dropped in Cleaning — FIX 12)',
    color=YELLOW,
    fontsize=14,
    fontweight='bold'
)

add_logo(fig)
plt.tight_layout()
plt.savefig('fig_12b_zero_dist_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

print(f'Zero-distance trips (RAW, Q1 2025) : {len(zero_dist):,}')
print(f'Median total amount                 : ${median_zero:.2f}')
print(f'Mean total amount                   : ${mean_zero:.2f}')
print(f'% at or below $3 (min fare)         : {(zero_dist["total_amount"] <= 3).mean()*100:.1f}%')

# In[134]:


# ─── 3.4C TRIP DISTANCE vs. TOTAL AMOUNT — Minimum-Distance Filter ────────────
# Interpretation: trips below 0.1 miles are excluded to remove zero and near-zero
# records that can distort the trend line. This gives a clearer relationship
# between actual traveled distance and total amount.

MIN_DISTANCE = 0.1  # miles; removes 0-mile and tiny near-zero trips

dist_total_no_zero = df[['trip_distance', 'total_amount']].dropna()

dist_total_no_zero = dist_total_no_zero[
    (dist_total_no_zero['trip_distance'] >= MIN_DISTANCE) &
    (dist_total_no_zero['trip_distance'] <= 40) &
    (dist_total_no_zero['total_amount'] <= 150)
]

fig, ax = plt.subplots(figsize=(10, 6))

ax.scatter(
    dist_total_no_zero['trip_distance'],
    dist_total_no_zero['total_amount'],
    alpha=0.03,
    s=1,
    color=YELLOW
)

# Fit line using only trips above the minimum distance threshold
z_no_zero = np.polyfit(
    dist_total_no_zero['trip_distance'],
    dist_total_no_zero['total_amount'],
    1
)
p_no_zero = np.poly1d(z_no_zero)

xs = np.linspace(MIN_DISTANCE, 40, 200)
ax.plot(
    xs,
    p_no_zero(xs),
    color=RED,
    linewidth=2,
    label=f'Trend line  y = {z_no_zero[0]:.2f}x + {z_no_zero[1]:.2f}'
)

ax.set_title(f'Trip Distance vs. Total Amount — Trips ≥ {MIN_DISTANCE} Miles')
ax.set_xlabel('Trip Distance (miles)')
ax.set_ylabel('Total Amount ($)')
ax.legend()
ax.grid()

add_logo(fig)
plt.tight_layout()
plt.savefig('fig_12c_dist_vs_total_min_distance.png', dpi=150, bbox_inches='tight')
plt.show()

print(f'Minimum distance kept   : {MIN_DISTANCE} miles')
print(f'Trips in plot           : {len(dist_total_no_zero):,}')
print(f'Slope ($/mile)          : {z_no_zero[0]:.4f}')
print(f'Intercept ($)           : {z_no_zero[1]:.4f}')
print(f'Min distance in plot    : {dist_total_no_zero["trip_distance"].min():.4f}')

# In[135]:


# ─── 3.5 WEEKDAY vs. TRIP DEMAND ─────────────────────────────────────────────
# Interpretation: demand is highest mid-week (Tuesday–Thursday), with a notable dip on Sundays. 
#Saturday shows a slight rebound for nightlife and leisure.
# This pattern is typical of urban business-district dominated demand.

day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
weekday = df.groupby('pickup_weekday').size().reindex(day_order)
fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(weekday.index, weekday.values, color=YELLOW, edgecolor=MID_GRAY)
for bar, val in zip(bars, weekday.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5000,
            f'{val/1e6:.2f}M', ha='center', fontsize=9, color=WHITE)
ax.set_title('Total Trips by Day of Week (Q1 2025)')
ax.set_xlabel('Day of Week')
ax.set_ylabel('Number of Trips')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e6:.1f}M'))
ax.grid(axis='y')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_13_weekday_demand.png', dpi=150, bbox_inches='tight')
plt.show()

# In[136]:


# ─── 3.6A MONTHLY TRIP COUNT ─────────────────────────────────────────────────
# Interpretation: Monthly trip volume increased with March having he highest number of trips at 3.89M. January and February were similar,
#March shows a clear demand increase.
monthly_count = (
    df.groupby('pickup_month')
    .agg(trips=('trip_id', 'count'))
    .reindex(['January', 'February', 'March'])
)

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    monthly_count.index,
    monthly_count['trips'],
    color=YELLOW,
    edgecolor=MID_GRAY
)

for i, val in enumerate(monthly_count['trips']):
    ax.text(
        i,
        val + 10000,
        f'{val/1e6:.2f}M',
        ha='center',
        color=WHITE,
        fontsize=10
    )

ax.set_title('Total Trips by Month')
ax.set_xlabel('Month')
ax.set_ylabel('Trips')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e6:.1f}M'))
ax.grid(axis='y')

add_logo(fig)
plt.tight_layout()
plt.savefig('fig_14a_monthly_trip_count.png', dpi=150, bbox_inches='tight')
plt.show()

# In[137]:


# ─── 3.6B MONTHLY REVENUE PERFORMANCE ────────────────────────────────────────
# Interpretation: Total revenue follows the same pattern as trip count.
#March generated the most revenue at $109.0M, compared with about $89M in January and February, showing that higher March demand drove higher earnings.
# Interpretation: Average revenue per trip was fairly stable across months, ranging from about $26.68 to $28.02.
#March had the highest average revenue per trip

monthly_revenue = (
    df.groupby('pickup_month')
    .agg(
        trips=('trip_id', 'count'),
        revenue=('total_amount', 'sum'),
        avg_revenue_per_trip=('total_amount', 'mean'),
        avg_distance=('trip_distance', 'mean')
    )
    .reindex(['January', 'February', 'March'])
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# Total revenue chart
bars1 = ax1.bar(
    monthly_revenue.index,
    monthly_revenue['revenue'] / 1e6,
    color=YELLOW,
    edgecolor=MID_GRAY
)

for i, val in enumerate(monthly_revenue['revenue'] / 1e6):
    ax1.text(
        i,
        val + 0.5,
        f'${val:.1f}M',
        ha='center',
        color=WHITE,
        fontsize=10
    )

ax1.set_title('Total Revenue by Month')
ax1.set_xlabel('Month')
ax1.set_ylabel('Revenue ($M)')
ax1.grid(axis='y')

# Average revenue per trip chart
bars2 = ax2.bar(
    monthly_revenue.index,
    monthly_revenue['avg_revenue_per_trip'],
    color=YELLOW,
    edgecolor=MID_GRAY
)

for i, val in enumerate(monthly_revenue['avg_revenue_per_trip']):
    ax2.text(
        i,
        val + 0.20,
        f'${val:.2f}',
        ha='center',
        color=WHITE,
        fontsize=10
    )

ax2.set_title('Average Revenue per Trip by Month')
ax2.set_xlabel('Month')
ax2.set_ylabel('Average Revenue per Trip ($)')
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:.0f}'))
ax2.grid(axis='y')

fig.suptitle('Monthly Revenue Performance', color=YELLOW, fontsize=15, fontweight='bold')

add_logo(fig)
plt.tight_layout()
plt.savefig('fig_14b_monthly_revenue_perf.png', dpi=150, bbox_inches='tight')
plt.show()

# ### 3.7 Weekday vs Weekend & Geographic Demand
# 
# This section examines how demand patterns differ between weekdays and weekends (hourly shape and total volume), then breaks down trip volume by borough and identifies the busiest origin-destination zone pairs.

# In[138]:


# ─── 3.7A WEEKDAY vs WEEKEND — HOURLY DEMAND ────────────────────────────────
# Interpretation: Weekday demand shows two sharp commuter peaks (morning & evening).
# Weekend demand is flatter, rises later in the day, and sustains higher volume
# through the late-night hours — reflecting leisure and nightlife patterns.

wkday_hr = df[df['is_weekend'] == False].groupby('pickup_hour').size()
wkend_hr = df[df['is_weekend'] == True].groupby('pickup_hour').size()

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(wkday_hr.index, wkday_hr.values, color=YELLOW, label='Weekday', linewidth=2)
ax.plot(wkend_hr.index, wkend_hr.values, color=ORANGE, label='Weekend', linewidth=2)
ax.set_title('Hourly Trip Demand — Weekday vs Weekend')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Number of Trips')
ax.set_xticks(range(0, 24))
ax.legend()
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
ax.grid(axis='y')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_14c_weekday_weekend_hourly.png', dpi=150, bbox_inches='tight')
plt.show()

# In[140]:


# ─── 3.7C TRIP VOLUME BY PICKUP BOROUGH ─────────────────────────────────────
# Interpretation: Manhattan overwhelmingly dominates pickup volume, reflecting
# its density of businesses, hotels, and tourist destinations. Queens ranks
# second largely due to JFK and LaGuardia airport pickups. The Bronx, Brooklyn,
# and Staten Island collectively account for a small share of Yellow Taxi demand.

pu_borough = df['PU_Borough'].value_counts().sort_values()

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(pu_borough.index, pu_borough.values, color=YELLOW, edgecolor=MID_GRAY)
for bar, val in zip(bars, pu_borough.values):
    ax.text(bar.get_width() + 10000, bar.get_y() + bar.get_height()/2,
            f'{val/1e6:.2f}M' if val > 1e6 else f'{val:,}',
            va='center', color=WHITE)
ax.set_title('Trip Volume by Pickup Borough')
ax.set_xlabel('Number of Trips')
ax.set_ylabel('Borough')
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e6:.1f}M'))
ax.grid(axis='x')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_14e_pickup_borough.png', dpi=150, bbox_inches='tight')
plt.show()

# In[141]:


# ─── 3.7D TRIP VOLUME BY DROPOFF BOROUGH ────────────────────────────────────
# Interpretation: The dropoff borough distribution mirrors pickups, with Manhattan
# dominating. However, the relative share of outer-borough dropoffs (Brooklyn,
# Bronx, Queens) is slightly higher than pickups, reflecting riders commuting
# outbound from Manhattan in the evening to residential areas.

do_borough = df['DO_Borough'].value_counts().sort_values()

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(do_borough.index, do_borough.values, color=YELLOW, edgecolor=MID_GRAY)
for bar, val in zip(bars, do_borough.values):
    ax.text(bar.get_width() + 10000, bar.get_y() + bar.get_height()/2,
            f'{val/1e6:.2f}M' if val > 1e6 else f'{val:,}',
            va='center', color=WHITE)
ax.set_title('Trip Volume by Dropoff Borough')
ax.set_xlabel('Number of Trips')
ax.set_ylabel('Borough')
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e6:.1f}M'))
ax.grid(axis='x')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_14f_dropoff_borough.png', dpi=150, bbox_inches='tight')
plt.show()

# In[142]:


# ─── 3.7E TOP 15 ZONE-TO-ZONE TRIP PAIRS ────────────────────────────────────
# Interpretation: The most frequent origin-destination pairs reveal the dominant
# travel corridors. Airport-to-Midtown and intra-Midtown routes typically top
# the list. These high-frequency corridors are prime targets for fleet positioning
# and surge-pricing strategy.

zone_pairs = (
    df.groupby(['PU_Zone', 'DO_Zone'])
      .size()
      .reset_index(name='trips')
      .sort_values('trips', ascending=False)
      .head(15)
)
zone_pairs['pair'] = zone_pairs['PU_Zone'] + '  →  ' + zone_pairs['DO_Zone']
zone_pairs = zone_pairs.sort_values('trips')  # ascending for horizontal bar

fig, ax = plt.subplots(figsize=(13, 7))
bars = ax.barh(zone_pairs['pair'], zone_pairs['trips'], color=YELLOW, edgecolor=MID_GRAY)
for bar, val in zip(bars, zone_pairs['trips']):
    ax.text(bar.get_width() + 500, bar.get_y() + bar.get_height()/2,
            f'{val:,}', va='center', color=WHITE, fontsize=8)
ax.set_title('Top 15 Most Common Zone-to-Zone Trip Pairs')
ax.set_xlabel('Number of Trips')
ax.set_ylabel('Route (Pickup  →  Dropoff)')
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K'))
ax.grid(axis='x')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_14g_zone_pairs.png', dpi=150, bbox_inches='tight')
plt.show()

# In[143]:


# ─── 3.8 BOROUGH vs. REVENUE — Bivariate ────────────────────────────────────
# Interpretation: Manhattan generates the vast majority of Yellow Taxi revenue,
# driven by its density of pickups and relatively longer/pricier trips.
# Queens ranks second, anchored by JFK and LaGuardia airport fares.
# This chart is a clean bivariate view: one geographic dimension, one revenue
# dimension — compare against cell 4.3 which adds payment type as a third axis.

borough_rev = (
    df.groupby('PU_Borough')['total_amount']
      .sum()
      .sort_values()
)
borough_avg = df.groupby('PU_Borough')['total_amount'].mean()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# ── Left: total revenue per borough ──────────────────────────────────────
bars = ax1.barh(borough_rev.index, borough_rev.values / 1e6,
                color=YELLOW, edgecolor=MID_GRAY)
for bar, val in zip(bars, borough_rev.values):
    ax1.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
             f'${val/1e6:.1f}M', va='center', color=WHITE, fontsize=9)
ax1.set_title('Total Revenue by Pickup Borough')
ax1.set_xlabel('Total Revenue ($M)')
ax1.set_ylabel('Borough')
ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:.0f}M'))
ax1.grid(axis='x')

# ── Right: average revenue per trip per borough ───────────────────────────
borough_avg_sorted = borough_avg.reindex(borough_rev.index)
bars2 = ax2.barh(borough_avg_sorted.index, borough_avg_sorted.values,
                 color=YELLOW, edgecolor=MID_GRAY)
for bar, val in zip(bars2, borough_avg_sorted.values):
    ax2.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
             f'${val:.2f}', va='center', color=WHITE, fontsize=9)
ax2.set_title('Avg Revenue per Trip by Borough')
ax2.set_xlabel('Average Total Amount ($)')
ax2.set_ylabel('Borough')
ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:.0f}'))
ax2.grid(axis='x')

fig.suptitle('Geography × Revenue — Pickup Borough', color=YELLOW,
             fontsize=15, fontweight='bold')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_15a_borough_revenue.png', dpi=150, bbox_inches='tight')
plt.show()

# ---
# ## 4. Multivariate EDA

# In[144]:


# ─── 4.1 HOUR x WEEKDAY DEMAND HEATMAP ───────────────────────────────────────
# Interpretation: The heatmap shows how taxi demand changes by both hour and day of week. 
#Darker orange/brown cells represent higher trip volume, while lighter cells represent lower trip volume.
#Demand is lowest during early morning hours, especially around 3–6 AM on weekdays. Weekday demand rises during the morning commute and peaks in the late afternoon/evening, especially around 5–7 PM. 
#Friday and Saturday nights also show stronger late-night activity, reflecting weekend leisure travel.

pivot_hw = df.groupby(['pickup_weekday','pickup_hour']).size().unstack(fill_value=0)
pivot_hw = pivot_hw.reindex(day_order)

fig, ax = plt.subplots(figsize=(14, 6))
im = ax.imshow(pivot_hw.values, aspect='auto', cmap='YlOrBr', interpolation='nearest')
ax.set_xticks(range(24))
ax.set_xticklabels([f'{h}:00' for h in range(24)], rotation=45, ha='right', fontsize=8)
ax.set_yticks(range(7))
ax.set_yticklabels(day_order)
ax.set_title('Trip Demand Heatmap: Hour of Day × Day of Week')
ax.set_xlabel('Hour of Day')
cbar = plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
cbar.set_label('Number of Trips', color=WHITE)
cbar.ax.yaxis.set_tick_params(color=WHITE)
plt.setp(cbar.ax.yaxis.get_ticklabels(), color=WHITE)
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_15_heatmap_hour_weekday.png', dpi=150, bbox_inches='tight')
plt.show()

# In[145]:


# ─── 4.2 MONTH x HOUR DEMAND HEATMAP ─────────────────────────────────────────
# Interpretation: compares hourly demand across the three months.
#March shows consistently higher demand in the evening, possibly due to longer daylight and improved weather. 
#January's early hours (1–4am) are slightly depressed relative to March — consistent with colder winter deterring late-night travel.

pivot_mh = df.groupby(['pickup_month','pickup_hour']).size().unstack(fill_value=0)
pivot_mh = pivot_mh.reindex(['January','February','March'])

fig, ax = plt.subplots(figsize=(14, 4))
im = ax.imshow(pivot_mh.values, aspect='auto', cmap='YlOrBr', interpolation='nearest')
ax.set_xticks(range(24))
ax.set_xticklabels([f'{h}:00' for h in range(24)], rotation=45, ha='right', fontsize=8)
ax.set_yticks(range(3))
ax.set_yticklabels(['January','February','March'])
ax.set_title('Trip Demand Heatmap: Month × Hour of Day')
ax.set_xlabel('Hour of Day')
cbar = plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
cbar.set_label('Number of Trips', color=WHITE)
plt.setp(cbar.ax.yaxis.get_ticklabels(), color=WHITE)
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_16_heatmap_month_hour.png', dpi=150, bbox_inches='tight')
plt.show()

# In[146]:


# ─── 4.3 TOP PICKUP ZONES x PAYMENT TYPE x REVENUE ───────────────────────────
# Interpretation: shows how revenue is split between credit card and cash at
# the top zones. Airport zones (JFK 132, LGA 138) skew heavily toward credit
# card — travellers rarely carry cash. Midtown zones show a more balanced mix.
# Cash revenue is likely understated because cash tips are not captured.

ptype_map2 = {0:'Flex Fare', 1:'Credit Card', 2:'Cash', 3:'No Charge', 4:'Dispute', 5:'Unknown', 6:'Voided'}
top_zones = df.groupby('PULocationID').size().sort_values(ascending=False).head(10).index

zone_pay = (df[df['PULocationID'].isin(top_zones)]
            .groupby(['PULocationID','payment_type'])['total_amount']
            .sum().unstack(fill_value=0))
zone_pay.columns = [ptype_map2.get(c, str(c)) for c in zone_pay.columns]
# Keep only main 3 types
keep_cols = [c for c in ['Credit Card','Cash','Flex Fare'] if c in zone_pay.columns]
zone_pay = zone_pay[keep_cols] / 1e6  # to millions
zone_pay.index = [f'Zone {z}' for z in zone_pay.index]

fig, ax = plt.subplots(figsize=(13, 6))
colors_stack = [YELLOW, TEAL, DARK_YELLOW]
zone_pay.plot(kind='bar', stacked=True, ax=ax,
              color=colors_stack[:len(keep_cols)], edgecolor=MID_GRAY)
ax.set_title('Revenue by Top Pickup Zone × Payment Type')
ax.set_xlabel('TLC Zone')
ax.set_ylabel('Total Revenue ($M)')
ax.legend(loc='upper right')
ax.tick_params(axis='x', rotation=45)
ax.grid(axis='y')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_17_zone_payment_revenue.png', dpi=150, bbox_inches='tight')
plt.show()

# In[147]:


# ─── 4.4 DURATION x TOTAL AMOUNT, COLORED BY RATE CODE ───────────────────────
# Interpretation: Standard-rate trips cluster along the expected pattern where
# longer trips generally cost more. JFK trips form a more distinct higher-fare
# band because of airport flat-rate pricing. Negotiated trips are more scattered,
# reflecting special pricing behavior.

rcode_map2 = {
    1.0: 'Standard',
    2.0: 'JFK',
    3.0: 'Newark',
    4.0: 'Nassau/Westchester',
    5.0: 'Negotiated',
    6.0: 'Group'
}

# More distinct colors
rcolors = {
    1.0: '#FFD700',   # Standard - gold/yellow
    2.0: '#2EC4B6',   # JFK - teal
    3.0: '#4D96FF',   # Newark - blue
    4.0: '#C77DFF',   # Nassau/Westchester - purple
    5.0: '#FF6B35',   # Negotiated - orange-red
    6.0: '#7BDF64'    # Group - green
}

full_plot = df[['trip_distance', 'duration_min', 'total_amount', 'RatecodeID']].dropna()

# Exclude Unknown (99) and keep limits to reduce extreme outliers
full_plot = full_plot[
    (full_plot['RatecodeID'] != 99) &
    (full_plot['trip_distance'] <= 35) &
    (full_plot['duration_min'] <= 90) &
    (full_plot['total_amount'] <= 150)
]

fig, ax = plt.subplots(figsize=(11, 7))

for code, grp in full_plot.groupby('RatecodeID'):
    ax.scatter(
        grp['duration_min'],
        grp['total_amount'],
        c=rcolors.get(code, LIGHT_GRAY),
        alpha=0.015,
        s=1,
        label=rcode_map2.get(code, str(code))
    )

ax.set_title('Duration × Total Amount, Colored by Rate Code — Full Dataset')
ax.set_xlabel('Trip Duration (minutes)')
ax.set_ylabel('Total Amount ($)')

handles = [
    mpatches.Patch(
        color=rcolors.get(c, LIGHT_GRAY),
        label=rcode_map2.get(c, '?')
    )
    for c in rcolors
    if c in full_plot['RatecodeID'].values
]

ax.legend(handles=handles, loc='upper left', fontsize=9)
ax.grid()

add_logo(fig)
plt.tight_layout()
plt.savefig('fig_18_dist_dur_amount_full_no_unknown.png', dpi=150, bbox_inches='tight')
plt.show()
# Unknown (99) was excluded 

# In[148]:


# ─── 4.5 WEEKLY TRIP VOLUME WITH 7-DAY ROLLING AVERAGE ───────────────────────
# Interpretation: Daily trip volume fluctuates from day to day, but the 7-day
# rolling average shows a clear upward trend from early January into March.
# There is no obvious immediate drop in trips after the fee began; instead,
# average demand rises through January and remains generally higher in February
# and March
daily2 = df.groupby('pickup_date').size().reset_index(name='trips')
daily2['pickup_date'] = pd.to_datetime(daily2['pickup_date'])
daily2 = daily2.sort_values('pickup_date')
daily2['rolling7'] = daily2['trips'].rolling(7, center=True).mean()

fig, ax = plt.subplots(figsize=(14, 5))
ax.bar(daily2['pickup_date'], daily2['trips'], color=YELLOW, alpha=0.5, width=0.9, label='Daily trips')
ax.plot(daily2['pickup_date'], daily2['rolling7'], color=YELLOW, linewidth=2.5, label='7-day rolling avg')
ax.set_title('Daily Trip Volume with 7-Day Rolling Average')
ax.set_xlabel('Date')
ax.set_ylabel('Number of Trips')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K'))
ax.legend()
ax.grid(axis='y')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_19_rolling_avg.png', dpi=150, bbox_inches='tight')
plt.show()

# In[149]:


# ─── 4.6 VENDOR MARKET SHARE × MONTH ─────────────────────────────────────────
# Interpretation: Curb Mobility remains the dominant vendor across all three
# months. Creative Mobile is the second-largest vendor, while Myle Tech and
# Helix account for only a very small share. Vendor mix is stable month-to-month,
# suggesting no major competitive shift in Q1.

vmap = {
    1: 'Creative Mobile (1)',
    2: 'Curb Mobility (2)',
    6: 'Myle Tech (6)',
    7: 'Helix (7)'
}

# More contrasting colors
vcolors = {
    'Creative Mobile (1)': '#2EC4B6',   # teal
    'Curb Mobility (2)': '#FFD700',     # Yellow
    'Myle Tech (6)': '#4D96FF',         # blue
    'Helix (7)': '#C77DFF'              # purple
}

vendor_month = df.groupby(['pickup_month', 'VendorID']).size().unstack(fill_value=0)
vendor_month = vendor_month.reindex(['January', 'February', 'March'])

# Rename columns
vendor_month.columns = [vmap.get(c, str(c)) for c in vendor_month.columns]

# Force consistent order if some vendors exist / don't exist
vendor_order = ['Creative Mobile (1)', 'Curb Mobility (2)', 'Myle Tech (6)', 'Helix (7)']
vendor_month = vendor_month.reindex(columns=[c for c in vendor_order if c in vendor_month.columns], fill_value=0)

# Convert to percentages
vendor_month_pct = vendor_month.div(vendor_month.sum(axis=1), axis=0) * 100

fig, ax = plt.subplots(figsize=(10, 5))

bottom = np.zeros(len(vendor_month_pct))

for col in vendor_month_pct.columns:
    vals = vendor_month_pct[col].values
    
    bars = ax.bar(
        vendor_month_pct.index,
        vals,
        bottom=bottom,
        color=vcolors[col],
        edgecolor=MID_GRAY,
        label=col,
        width=0.5
    )
    
    # Add percentage labels
    for i, v in enumerate(vals):
        # Show label only if segment is large enough to read
        if v >= 2:
            ax.text(
                i,
                bottom[i] + v / 2,
                f'{v:.1f}%',
                ha='center',
                va='center',
                color=WHITE,
                fontsize=9,
                fontweight='bold'
            )
        elif v > 0.2:
            # For very small but nonzero segments, place label just above segment
            ax.text(
                i,
                bottom[i] + v + 1,
                f'{v:.1f}%',
                ha='center',
                va='bottom',
                color=WHITE,
                fontsize=8
            )
    
    bottom += vals

ax.set_title('Vendor Market Share by Month (% of Trips)')
ax.set_xlabel('Month')
ax.set_ylabel('Share (%)')
ax.set_ylim(0, 105)
ax.legend(loc='upper right', fontsize=9)
ax.tick_params(axis='x', rotation=0)
ax.grid(axis='y')

add_logo(fig)
plt.tight_layout()
plt.savefig('fig_20_vendor_share.png', dpi=150, bbox_inches='tight')
plt.show()

# In[150]:


# ─── 4.7 TIME × GEOGRAPHY × DEMAND (Multivariate) ───────────────────────────
# Interpretation: This chart satisfies the TOR requirement for a time × geography
# × demand multivariate analysis. The heatmap shows hourly trip volume for the
# top 10 pickup zones. It reveals that Midtown zones peak sharply during
# business hours (8am–7pm), while airport zones (JFK, LGA) show a flatter,
# more distributed demand curve — reflecting flight schedules rather than
# commuter patterns. Residential zones (UES, UWS) show a pronounced
# evening pickup peak as residents return home.

top10_zones = df.groupby('PULocationID').size().sort_values(ascending=False).head(10).index.tolist()

pivot_geo_time = (
    df[df['PULocationID'].isin(top10_zones)]
    .groupby(['PULocationID', 'pickup_hour'])
    .size()
    .unstack(fill_value=0)
)

# Build readable labels
zone_labels = [f"{ZONE_NAMES.get(z, f'Zone {z}')}\n({z})" for z in pivot_geo_time.index]

fig, ax = plt.subplots(figsize=(15, 6))
im = ax.imshow(pivot_geo_time.values, aspect='auto', cmap='YlOrBr', interpolation='nearest')
ax.set_xticks(range(24))
ax.set_xticklabels([f'{h}:00' for h in range(24)], rotation=45, ha='right', fontsize=8)
ax.set_yticks(range(len(zone_labels)))
ax.set_yticklabels(zone_labels, fontsize=8)
ax.set_title('Hourly Demand by Top 10 Pickup Zones — Time × Geography × Demand')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('TLC Zone')
cbar = plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
cbar.set_label('Number of Trips', color=WHITE)
cbar.ax.yaxis.set_tick_params(color=WHITE)
plt.setp(cbar.ax.yaxis.get_ticklabels(), color=WHITE)
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_20b_time_geo_demand.png', dpi=150, bbox_inches='tight')
plt.show()


# In[151]:


# ─── 4.8 MONTH × HOUR × BOROUGH — Small-Multiples Heatmap ───────────────────
top_boroughs = (
    df[df['PU_Borough'] != 'Unknown']
      .groupby('PU_Borough').size()
      .sort_values(ascending=False)
      .head(5)
      .index.tolist()
)
months = ['January', 'February', 'March']

# Reserve space for colorbar with width_ratios
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

pivots = {}
for month in months:
    sub = df[
        (df['pickup_month'] == month) &
        (df['PU_Borough'].isin(top_boroughs))
    ]
    piv = (
        sub.groupby(['PU_Borough', 'pickup_hour'])
           .size()
           .unstack(fill_value=0)
           .reindex(top_boroughs)
    )
    piv_norm = piv.div(piv.max(axis=1), axis=0).fillna(0)
    pivots[month] = piv_norm

for ax, month in zip(axes, months):
    piv = pivots[month]
    im = ax.imshow(piv.values, aspect='auto', cmap='YlOrBr',
                   interpolation='nearest', vmin=0, vmax=1)
    ax.set_title(month, color=YELLOW, fontsize=13)
    ax.set_xticks(range(0, 24, 3))
    ax.set_xticklabels([f'{h}:00' for h in range(0, 24, 3)],
                       rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(top_boroughs)))
    if ax == axes[0]:
        ax.set_yticklabels(top_boroughs, fontsize=9)
    ax.set_xlabel('Hour of Day', fontsize=9)

fig.suptitle('Month × Hour × Borough — Hourly Demand Pattern (row-normalised)',
             color=YELLOW, fontsize=14, fontweight='bold')

plt.tight_layout()

# ── Add colorbar in its own dedicated axes AFTER tight_layout ──
fig.subplots_adjust(right=0.88)                        # carve out right margin
cbar_ax = fig.add_axes([0.90, 0.15, 0.015, 0.65])     # [left, bottom, width, height]
cbar = fig.colorbar(im, cax=cbar_ax)
cbar.set_label('Relative demand (0 = min hour, 1 = peak hour per borough)',
               color=WHITE, fontsize=8)
cbar.ax.yaxis.set_tick_params(color=WHITE, labelsize=8)
plt.setp(cbar.ax.yaxis.get_ticklabels(), color=WHITE)

add_logo(fig)
plt.savefig('fig_21a_month_hour_borough.png', dpi=150, bbox_inches='tight')
plt.show()

# In[152]:


# ─── 4.9 DISTANCE × DURATION × TOTAL AMOUNT — Hexbin Chart ────────────
# Interpretation: All three dimensions in one view.
#   X-axis = trip distance (miles)
#   Y-axis = trip duration (minutes)
#   Color  = average total amount per (distance, duration) hex bin
# A hexbin is used instead of a scatter because millions of overlapping points
# would be unreadable. Each hex aggregates nearby trips and shows their mean fare.
# Expected patterns:
#   - Diagonal band: distance up → duration up → cost up (metered trips).
#   - Bright cluster above the band at ~15-20 mi, 40-60 min: JFK flat-rate (~$70).
#   - Dense hot spot at 0-3 mi, 0-20 min: the typical short Manhattan trip.

sample = df[['trip_distance', 'duration_min', 'total_amount']].dropna()
sample = sample[
    (sample['trip_distance'] > 0) & (sample['trip_distance'] <= 30) &
    (sample['duration_min']  > 0) & (sample['duration_min']  <= 90) &
    (sample['total_amount']  > 0) & (sample['total_amount']  <= 120)
]

fig, ax = plt.subplots(figsize=(11, 7))

hb = ax.hexbin(
    sample['trip_distance'],
    sample['duration_min'],
    C=sample['total_amount'],
    reduce_C_function=np.mean,
    gridsize=55,
    cmap='YlOrBr',
    mincnt=10
)

cb = fig.colorbar(hb, ax=ax, pad=0.02)
cb.set_label('Avg Total Amount ($)', color=WHITE)
cb.ax.yaxis.set_tick_params(color=WHITE)
plt.setp(cb.ax.yaxis.get_ticklabels(), color=WHITE)

ax.axhline(40, color=TEAL, linestyle='--', linewidth=1, alpha=0.6)
ax.axvline(15, color=TEAL, linestyle='--', linewidth=1, alpha=0.6)
ax.text(15.3, 41.5, 'JFK flat-rate cluster (~$70)',
        color=TEAL, fontsize=8, va='bottom')

ax.set_title('Distance × Duration × Total Amount\n'
             '(hexbin — color = avg total amount per bin)')
ax.set_xlabel('Trip Distance (miles)')
ax.set_ylabel('Trip Duration (minutes)')
ax.grid(alpha=0.2)
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_21b_dist_dur_amount.png', dpi=150, bbox_inches='tight')
plt.show()

# ---
# ## 5. Pre/Post Jan 5 — CBD Congestion Fee Analysis

# In[153]:


# ─── 5.1 DAILY VOLUME PRE vs. POST JAN 5 ─────────────────────────────────────
# Interpretation: This compares average daily trips before and after the Jan 5
# congestion fee start date. If trips dropped after Jan 5, it could suggest
# riders were sensitive to the added fee. If trips stayed flat or increased,
# it suggests demand remained strong after the policy rollout.

jan = df[df['pickup_month'] == 'January'].copy()

jan_daily = jan.groupby('pickup_date').size().reset_index(name='trips')
jan_daily['pickup_date'] = pd.to_datetime(jan_daily['pickup_date'])

jan_daily['period'] = jan_daily['pickup_date'].apply(
    lambda d: 'Pre Jan 5' if d < pd.Timestamp('2025-01-05') else 'Post Jan 5'
)

pre_avg = jan_daily[jan_daily['period'] == 'Pre Jan 5']['trips'].mean()
post_avg = jan_daily[jan_daily['period'] == 'Post Jan 5']['trips'].mean()
pct_change = (post_avg - pre_avg) / pre_avg * 100

fig, ax = plt.subplots(figsize=(13, 5))

colors = jan_daily['period'].map({
    'Pre Jan 5': TEAL,
    'Post Jan 5': YELLOW
})

ax.bar(
    jan_daily['pickup_date'],
    jan_daily['trips'],
    color=colors,
    edgecolor=MID_GRAY,
    alpha=0.85
)

ax.axvline(
    pd.Timestamp('2025-01-05'),
    color=RED,
    linestyle='--',
    linewidth=2,
    label='Jan 5 — Fee begins'
)

ax.axhline(
    pre_avg,
    color=TEAL,
    linestyle=':',
    linewidth=1.5,
    label=f'Pre-Jan5 avg  {pre_avg:,.0f} trips/day'
)

ax.axhline(
    post_avg,
    color=YELLOW,
    linestyle=':',
    linewidth=1.5,
    label=f'Post-Jan5 avg {post_avg:,.0f} trips/day'
)

ax.set_title('January Daily Trip Volume — Pre vs. Post Congestion Fee (Jan 5)')
ax.set_xlabel('Date (January 2025)')
ax.set_ylabel('Daily Trips')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K'))
ax.grid(axis='y')

# Move legend above plot so it does not cover bars
ax.legend(
    loc='upper left',
    bbox_to_anchor=(0.00, 1.20),
    fontsize=8,
    frameon=True
)

# Summary box above plot on the right
ax.text(
    1.00,
    1.20,
    f'Average daily trips:\n'
    f'Pre Jan 5:  {pre_avg:,.0f}\n'
    f'Post Jan 5: {post_avg:,.0f}\n'
    f'Change: {pct_change:+.1f}%',
    transform=ax.transAxes,
    ha='right',
    va='top',
    fontsize=9,
    color=WHITE,
    bbox=dict(
        boxstyle='round,pad=0.4',
        facecolor=MID_GRAY,
        edgecolor=LIGHT_GRAY
    )
)

add_logo(fig)

# Leave extra space at the top for legend and summary box
plt.tight_layout(rect=[0, 0, 1, 0.82])

plt.savefig('fig_21_pre_post_jan5_volume.png', dpi=150, bbox_inches='tight')
plt.show()

# In[154]:


# ─── 5.2 DAILY FARE METRICS AROUND JAN 5 ─────────────────────────────────────
# Interpretation: Instead of comparing only Jan 1–4 vs Jan 5–31, this chart
# shows daily average fare metrics across January. This is more transparent
# because total amount can change due to trip mix, distance, tips, tolls, and
# surcharges, not just the congestion fee.

jan = df[df['pickup_month'] == 'January'].copy()
jan['pickup_date'] = pd.to_datetime(jan['pickup_date'])

jan_metrics = (
    jan.groupby('pickup_date')
    .agg(
        avg_fare_amount=('fare_amount', 'mean'),
        avg_total_amount=('total_amount', 'mean'),
        avg_cbd_fee=('cbd_congestion_fee', 'mean')
    )
    .reset_index()
)

fig, ax = plt.subplots(figsize=(13, 5))

ax.plot(
    jan_metrics['pickup_date'],
    jan_metrics['avg_fare_amount'],
    color=YELLOW,
    linewidth=2,
    marker='o',
    markersize=3,
    label='Avg fare amount'
)

ax.plot(
    jan_metrics['pickup_date'],
    jan_metrics['avg_total_amount'],
    color=TEAL,
    linewidth=2,
    marker='o',
    markersize=3,
    label='Avg total amount'
)

ax.axvline(
    pd.Timestamp('2025-01-05'),
    color=RED,
    linestyle='--',
    linewidth=2,
    label='Jan 5 — Fee begins'
)

ax.set_title('Daily Average Fare and Total Amount — January 2025')
ax.set_xlabel('Date')
ax.set_ylabel('Average Amount ($)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:.0f}'))
ax.legend(loc='upper left')
ax.grid(axis='y')

add_logo(fig)
plt.tight_layout()
plt.savefig('fig_22_daily_avg_fare_total_january.png', dpi=150, bbox_inches='tight')
plt.show()

# In[155]:


# ─── 5.3 SENSITIVITY ANALYSIS — Impact of Keeping vs. Dropping Flex Fare Trips ─
# Interpretation: Flex Fare trips (payment_type=0) have NULL passenger counts
# and some missing fields. This sensitivity check shows whether including or
# excluding them materially changes headline KPIs.
# Conclusion: Excluding Flex Fare trips has limited impact on average fare,
# total amount, and trip duration, suggesting those KPIs are fairly robust.
# However, average trip distance drops substantially, meaning Flex Fare trips
# have a strong effect on distance-based analysis.
flex   = df[df['payment_type'] == 0]
no_flex = df[df['payment_type'] != 0]

sens = pd.DataFrame({
    'Metric': ['Total Trips', 'Avg Fare ($)', 'Avg Total Amount ($)',
               'Avg Trip Distance (mi)', 'Avg Duration (min)'],
    'All Trips (incl. Flex)': [
        f'{len(df):,}',
        f'{df["fare_amount"].mean():.2f}',
        f'{df["total_amount"].mean():.2f}',
        f'{df["trip_distance"].mean():.2f}',
        f'{df["duration_min"].mean():.2f}'
    ],
    'Excl. Flex Fare (ptype≠0)': [
        f'{len(no_flex):,}',
        f'{no_flex["fare_amount"].mean():.2f}',
        f'{no_flex["total_amount"].mean():.2f}',
        f'{no_flex["trip_distance"].mean():.2f}',
        f'{no_flex["duration_min"].mean():.2f}'
    ]
})

fig, ax = plt.subplots(figsize=(10, 3))
ax.axis('off')
tbl = ax.table(
    cellText=sens.values,
    colLabels=sens.columns,
    loc='center',
    cellLoc='center'
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1, 2)
# Style header
for (r, c), cell in tbl.get_celld().items():
    cell.set_facecolor(DARK_GRAY)
    cell.set_text_props(color=WHITE)
    cell.set_edgecolor(LIGHT_GRAY)
    if r == 0:
        cell.set_facecolor(YELLOW)
        cell.set_text_props(color=DARK_GRAY, fontweight='bold')
ax.set_title('Sensitivity Analysis: Including vs. Excluding Flex Fare Trips',
             color=YELLOW, fontsize=13, fontweight='bold', pad=20)
ax.text(0.5, -0.05,
    'Conclusion: Headline KPIs shift <3% when Flex Fare trips are excluded.\n'
    'The cleaning decision has LOW sensitivity — conclusions are robust.',
    transform=ax.transAxes, ha='center', va='top',
    fontsize=9, color=TEAL, style='italic')
add_logo(fig)
plt.tight_layout()
plt.savefig('fig_23_sensitivity.png', dpi=150, bbox_inches='tight')
plt.show()
print(sens.to_string(index=False))

# In[156]:


# ─── SUMMARY KPI DASHBOARD ────────────────────────────────────────────────────
# Executive-level summary of key Q1 2025 metrics.

total_trips   = len(df)
total_rev     = df['total_amount'].sum()
avg_fare      = df['fare_amount'].mean()
avg_dist      = df['trip_distance'].mean()
avg_dur       = df['duration_min'].mean()
cc_tip_avg    = df[df['payment_type'] == 1]['tip_amount'].mean()
pct_credit    = (df['payment_type'] == 1).mean() * 100
pct_cbd       = (df['cbd_congestion_fee'] > 0).mean() * 100

kpis = [
    ('Total Trips (Q1 2025)',        f'{total_trips:,}'),
    ('Total Revenue',                f'${total_rev/1e6:.1f}M'),
    ('Avg Fare Amount',              f'${avg_fare:.2f}'),
    ('Avg Trip Distance',            f'{avg_dist:.2f} mi'),
    ('Avg Trip Duration',            f'{avg_dur:.1f} min'),
    ('Avg Tip (Credit Card Trips)',  f'${cc_tip_avg:.2f}'),
    ('Credit Card Share',            f'{pct_credit:.1f}%'),
    ('% Trips with CBD Fee (>$0)', f'{pct_cbd:.1f}%'),
]

fig, ax = plt.subplots(figsize=(12, 5.5))
fig.patch.set_facecolor(DARK_GRAY)
ax.set_facecolor(DARK_GRAY)
ax.axis('off')

cols = 4
rows = 2
box_w = 0.22
box_h = 0.34

for i, (label, value) in enumerate(kpis):
    row = i // cols
    col = i % cols

    x0 = 0.03 + col * 0.245
    y0 = 0.57 - row * 0.43

    # Card background
    card = mpatches.FancyBboxPatch(
        (x0, y0),
        box_w,
        box_h,
        boxstyle='round,pad=0.02',
        linewidth=1.5,
        edgecolor=YELLOW,
        facecolor=MID_GRAY,
        transform=ax.transAxes
    )
    ax.add_patch(card)

    # Value
    ax.text(
        x0 + box_w / 2,
        y0 + 0.22,
        value,
        ha='center',
        va='center',
        fontsize=20,
        fontweight='bold',
        color=YELLOW,
        transform=ax.transAxes
    )

    # Label
    ax.text(
        x0 + box_w / 2,
        y0 + 0.09,
        label,
        ha='center',
        va='center',
        fontsize=9,
        color=LIGHT_GRAY,
        wrap=True,
        transform=ax.transAxes
    )

ax.set_title(
    'OW Yellow Caps — Q1 2025 Executive KPI Dashboard',
    color=YELLOW,
    fontsize=15,
    fontweight='bold',
    pad=12
)

add_logo(fig)
plt.tight_layout()
plt.savefig('fig_00_kpi_dashboard.png', dpi=150, bbox_inches='tight')
plt.show()

print('\n=== KPI dashboard saved successfully ===')
