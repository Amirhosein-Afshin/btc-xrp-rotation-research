# Folds

25 rows are purged because their label reaches into validation, and 72 more are left out as an embargo.

## Outer folds, expanding

| outer | train start | train end | validation start | validation end | train rows | validation rows |
|---|---|---|---|---|---|---|
| 1 | 2018-06-01 | 2020-05-26 | 2020-05-31 | 2021-03-19 | 16,811 | 6,924 |
| 2 | 2018-06-01 | 2021-03-15 | 2021-03-19 | 2022-01-05 | 23,735 | 6,925 |
| 3 | 2018-06-01 | 2022-01-01 | 2022-01-05 | 2022-10-24 | 30,660 | 6,886 |
| 4 | 2018-06-01 | 2022-10-20 | 2022-10-25 | 2023-08-13 | 37,546 | 7,010 |
| 5 | 2018-06-01 | 2023-08-09 | 2023-08-13 | 2024-05-31 | 44,556 | 7,016 |
| 6 | 2018-06-01 | 2024-05-27 | 2024-05-31 | 2025-03-19 | 51,572 | 6,991 |

Row counts include only hours with a complete label and every column whose source covers the sample. The three inner folds of each
outer fold, and the rolling variant, are in `outputs/p05_20261228T193147Z_7149/folds.csv`.
