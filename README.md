# NYC Yellow Taxi Data Visualization

A simple data visualization project using New York City yellow taxi trips from January to March 2025. The goal was to find out when and where taxis are busiest.

## What I Found

- Some hours of the day are much busier than others.
- Most trips start and end in a small number of busy locations.

## What This Project Does

- Loads the taxi trip data with `pandas` and cleans it.
- Finds the busiest hours of the day.
- Finds the busiest locations.
- Shows each result in a chart made with `Matplotlib`.
- Summarizes everything in a presentation (`presentation.pdf`).

## Tools Used

- Python
- pandas
- Matplotlib
- Jupyter Notebook

## Files

- `Nyc_YellowCaps.ipynb`: the code and charts
- `presentation.pdf`: the slides
- `data/`: the taxi data, and the cleaned version

## Data Source

NYC Taxi & Limousine Commission (TLC) trip record data, January to March 2025:
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

## How to Run

Install the libraries:

```
pip install pandas matplotlib jupyter
```

Then open the notebook and run all the cells:

```
jupyter notebook
```

## What I Learned

- How to load and clean a real dataset with pandas.
- How to group data by hour and by location to find patterns.
- How to choose charts that make a pattern easy to see.

## Author

Hamza Abuloha, Data Science and AI student at PSUT
[LinkedIn](https://www.linkedin.com/in/hamza-abuloha-a02b9b373/)
