# NYC Yellow Taxi Data Analysis (Jan-Mar 2025)

A team data analysis and visualization project using New York City yellow taxi trips from January to March 2025. We cleaned the data, explored it with charts, and checked what happened after the congestion fee started on January 5, 2025.

**Team project (6 students):** Eman Al Masri, Lana Mohtaseb, Hamza Abuloha, Hamza AlShaarawi, Noor Shahed, Sameer Abboud

## What the Project Does

1. **Data cleaning:** removes impossible records (negative or zero fares, zero-length trips, trips outside the date range, unknown zones) and keeps a cleaning log of every decision.
2. **Single-variable analysis:** daily trips, distance, duration, fare, passengers, payment type, and rate code.
3. **Two-variable analysis:** trips by hour, weekday, month, and borough; top pickup and drop-off zones; distance vs. total amount; tips.
4. **Multi-variable analysis:** heatmaps of hour x weekday, month x hour, and zone x hour; a revenue breakdown by zone and payment type.
5. **Congestion fee check:** compares trips and fares before and after January 5.
6. **Summary dashboard:** one chart with the main numbers.

## Main Findings

- Demand has two peaks: the morning rush (8-9 AM) and the evening rush (6-7 PM).
- Manhattan has most of the pickups.
- March had the most trips and the most revenue of the three months.
- Most trips are short, and most riders travel alone.

## Tools Used

- Python
- pandas and NumPy (data handling)
- Matplotlib (charts)

## Files

| File | Description |
| --- | --- |
| `Nyc_YellowCaps.py` | The full analysis code |
| `Nyc_YellowCaps.ipynb` | The same code as a notebook, with charts |
| `presentation.pdf` | Slides with the results |

## Data

- Source: NYC Taxi & Limousine Commission (TLC) Trip Record Data: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
- The code reads a cleaned file called `Project_master_clean.parquet`, so put it in the same folder before running.
- The zone names file (`taxi_zone_lookup.csv`) is downloaded automatically by the code.

## How to Run

```
pip install pandas numpy matplotlib pyarrow
python Nyc_YellowCaps.py
```

The charts are saved as PNG files in the same folder.

## What I Learned

- How to clean a large real dataset and document each cleaning decision.
- How to find patterns by grouping data by hour, day, month, and location.
- How to pick the right chart for each question.
- How to work in a team on one analysis.

## Author

Hamza Abuloha, Data Science and AI student at PSUT
[LinkedIn](https://www.linkedin.com/in/hamza-abuloha-a02b9b373/)
