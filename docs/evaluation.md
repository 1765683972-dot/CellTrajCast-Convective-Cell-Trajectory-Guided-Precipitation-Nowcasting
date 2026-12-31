# Verification protocol

Each sample contains five observed frames followed by twenty forecast leads. Only
the twenty future fields contribute to scores. A lead is one time step, starting
at 1. The first lead is 6 minutes ahead on Shanghai and 5 minutes on SEVIR.

## Pixel scores

The evaluator clips predictions to [0, 1] and rejects nonfinite values.
Truth must lie in [0, 1]. Both fields are multiplied by the dataset scale
before applying an inclusive threshold. For each lead and threshold, the
evaluator sums pixel counts across samples before computing any ratios.

Let H denote hits, F false alarms, M misses, C correct negatives, and
N = H + F + M + C. The implementation adds ε = 10⁻⁷ to the denominators.

| Score | Formula |
| --- | --- |
| CSI | H / (H + F + M + ε) |
| POD | H / (H + M + ε) |
| FAR, false alarm ratio | F / (H + F + ε) |
| Expected hits E | (H + F)(H + M) / (N + ε) |
| ETS | (H − E) / (H + F + M − E + ε) |
| HSS | 2 ETS / (1 + ETS + ε) |

CSI-M is the arithmetic mean of CSI over all leads and thresholds. Empty
event unions contribute zero. The report includes the corresponding mean
over leads 11–20, per-threshold means and each lead separately.

MAE and MSE are per-pixel errors on the normalized fields. The report also
provides spatial sums averaged across samples. SSIM is computed per sample
and lead with a 7×7 window and data range 1. The denominator for the sample
average includes the same ε. Counts have axes [lead, threshold, category]
in the order TN, FP, FN, TP.

## Object scores from track masks

The optional scorer consumes externally computed tracks. For comparable
experiments, use the same detector and tracker for both observed and predicted
radar fields and for every model. Initialize the tracker with the same history
in both branches. Track each branch independently and discard the history
labels before scoring. Use final forecast fields, without model-specific
object predictions. Zero means background. Positive integer IDs persist over
time within a branch. Regions smaller than six pixels are excluded per frame.

### Cumulative trajectory matching quality (TQ)

At lead t, a track comprises its masks over leads 1 through t. For each
observed and predicted pair, sum intersections across time and divide by
the sum of unions. A strict tube IoU greater than 0.5 yields a match.
Disjoint instance masks make these matches one-to-one. A tie at 0.5 fails.

TQ = sum of matched tube IoUs / (TP + 0.5 FP + 0.5 FN).

TQ at lead 20 therefore covers the full forecast. This cumulative measure
is inspired by video panoptic quality. It is specific to this protocol.

### Strong-echo area error (ARE)

Match regions independently at each frame with IoU ≥ 0.1. Maximize the
number of valid pairs first and total IoU second. Count strong pixels
within each region at 35 and 40 on Shanghai or 160, 181 and 219 on SEVIR.

The numerator sums absolute differences in strong area for matched pairs,
missed observed areas, and unmatched predicted areas. The denominator sums
all observed strong areas. ARE is a ratio and can exceed 1. Multiply by
100 only when reporting percentages.

Both object scores pool their additive statistics across samples before
division at each lead. A zero denominator produces JSON null. Means omit
undefined leads. The report includes the raw statistics for auditing.
