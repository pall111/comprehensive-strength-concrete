# Step 1: Data Preprocessing (`run_pipeline.py`)

## What it does

Takes the raw Excel file from the lab and converts it into a clean, usable CSV file.

## Why we need this

The raw Excel file is messy:
- It has merged cells and multi-row headers
- Strength values for 3 different ages (3-day, 7-day, 28-day) are in the same row
- Mix codes like `O100S90FS10` need to be decoded into actual numbers
- There are duplicate rows from the statistical sampling process

We can't feed messy data into an ML model. This step fixes all of that.

## What happens inside (flow)

```
Raw Excel File (330 rows, merged headers)
    |
    v
1. Auto-detect merged/multi-row headers
    |
    v
2. Decode mix codes into WFS replacement %
   Example: O100S90FS10 --> WFS = 10%, Sand = 90%
   Example: CM --> WFS = 0% (control mix)
    |
    v
3. Melt wide format into long format
   BEFORE: 1 row = 3 strengths (3d, 7d, 28d)
   AFTER:  1 row = 1 strength at 1 age
    |
    v
4. Remove 46 duplicate rows
    |
    v
5. Validate data types (make sure numbers are numbers)
    |
    v
6. Check for missing values (found zero)
    |
    v
Clean CSV File (848 rows, 5 columns)
```

## Input

- `data/raw/work_statistical_sampling_356_joint.xlsx`

## Output

- `data/processed/cleaned_concrete_data.csv`

## Final columns in the CSV

| Column | Type | Example | Meaning |
|--------|------|---------|---------|
| Mix | Text | CM, O100S90FS10 | Mix code |
| Replacement_Percentage | Number | 0, 5, 10, 15... | % of sand replaced by WFS |
| Water_Cement_Ratio | Number | 0.35, 0.40, 0.45 | Water to cement ratio |
| Age | Number | 3, 7, 28 | Curing days |
| Strength | Number | 8.4 to 62.2 | Compressive strength in MPa |

## Command

```
python run_pipeline.py
```
