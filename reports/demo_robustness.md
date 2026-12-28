# Demo robustness

Written by `python -m skyrescue.demo.robustness`. Do not edit by hand.

The final rule on the validation photos, clean and damaged with OpenCV and numpy. The damage is added after the photo was made small.

| condition | what was done | macro-F1 | missed disasters | NOT SURE | false alarms |
| --- | --- | --- | --- | --- | --- |
| clean | the photo as it is | 0.943 | 2.0% (6 of 306) | 6.5% | 2.0% |
| blur | Gaussian blur, sigma 2.0 pixels | 0.804 | 4.9% (15 of 306) | 17.5% | 1.8% |
| dark | brightness times 0.4 | 0.887 | 5.2% (16 of 306) | 10.3% | 1.8% |
| haze | mixed with 45% light grey | 0.861 | 5.2% (16 of 306) | 11.1% | 1.5% |
| noise | random noise, standard deviation 20 of 255 | 0.579 | 39.9% (122 of 306) | 11.2% | 0.0% |

- Macro-F1 looks only at the top class. The other columns use the full rule.
- Compare the rows with the clean row. The thresholds were chosen on these same photos, so the clean row is too optimistic; the honest numbers are in the calibration report.
- Nothing was tuned on this table, and nothing should be.
- Real smoke, night or camera shake can look different from this simple damage.
