# Demo robustness

Written by `python -m skyrescue.demo.robustness`. Do not edit by hand.

The final rule on the validation photos, clean and damaged with OpenCV and numpy. The damage is added after the photo was made small.

| condition | what was done | macro-F1 | missed disasters | NOT SURE | false alarms | above noise limit |
| --- | --- | --- | --- | --- | --- | --- |
| clean | the photo as it is | 0.943 | 2.0% (6 of 306) | 6.5% | 2.0% | 1.0% |
| blur | Gaussian blur, sigma 2.0 pixels | 0.804 | 4.9% (15 of 306) | 17.5% | 1.8% | 0.0% |
| dark | brightness times 0.4 | 0.887 | 5.2% (16 of 306) | 10.3% | 1.8% | 0.0% |
| haze | mixed with 45% light grey | 0.861 | 5.2% (16 of 306) | 11.1% | 1.5% | 0.1% |
| noise | random noise, standard deviation 20 of 255 | 0.579 | 0.0% (0 of 306) | 89.7% | 0.0% | 99.0% |

- Macro-F1 looks only at the top class. The other columns use the full rule.
- Compare the rows with the clean row. The thresholds were chosen on these same photos, so the clean row is too optimistic; the honest numbers are in the calibration report.
- No strength, threshold or limit was tuned on this table, and none should be.
- The noise check itself was added after an earlier version of this table showed that 122 of 306 noisy disasters were called NORMAL. So the noise row shows whether the repair works on the problem it was made for. It is not independent evidence.
- Real smoke, night or camera shake can look different from this simple damage.
