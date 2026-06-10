# Data Notes

Raw source:
- Kaggle dataset: `samithsachidanandan/german-power-consumption`
- Title: `German Power Consumption`
- License: `MIT`
- Expected update frequency: `daily`

Local acquisition command:

```powershell
C:\Users\USER\AppData\Roaming\Python\Python314\Scripts\kaggle.exe datasets download samithsachidanandan/german-power-consumption -p .downloads\german_power_consumption --unzip
```

Expected local CSV:

```text
C:\Users\USER\Documents\Energy Kaggle Agent\.downloads\german_power_consumption\power_consumption_germany.csv
```

The project code reads the Kaggle CSV from the shared workspace download folder to avoid duplicating a 190MB+ file inside the project tree.

Validation notes from the latest run:

- Coverage is `2015-01-01 00:00:00+01:00` through `2026-06-07 23:45:00+02:00`.
- The file contains two major contiguous segments separated by a large gap from `2018-09-30T23:45:00+02:00` to `2019-01-01T00:00:00+01:00`.
- It also contains recurring `23:30:00` year-boundary jumps plus one `22:30:00` daylight-saving jump, so downstream code should not assume every lag is safe based on row offsets alone.
- The training code now validates exact timestamp spacing before using 15-minute, 24-hour, or 7-day lag features.
