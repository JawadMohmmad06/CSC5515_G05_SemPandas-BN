# Human test set check

Questions: **307** · code errors: **0** · to look at: **5** · clean: **302**

## Quotas

| Target | Have | Need | |
|---|---|---|---|
| Total | 307 | 300 | ✓ |
| bangla | 124 | 100 | ✓ |
| banglish | 122 | 100 | ✓ |
| mixed | 61 | 60 | ✓ |
| filter | 86 | 25 | ✓ |
| groupby | 55 | 25 | ✓ |
| pivot | 27 | 25 | ✓ |
| date | 32 | 25 | ✓ |
| string | 36 | 25 | ✓ |
| join | 32 | 25 | ✓ |
| multi-step | 39 | 25 | ✓ |

Tables used: 34 (questions per table: min 9, max 10)
Topics that clash with training topics: none
Questions identical to a training/dev question: none
Exact duplicate questions: 0 · near-duplicates (≥75% similar): 0

## Questions to fix or confirm

| id | status | question | issues |
|---|---|---|---|
| h117 | check | ১৭০০ সালের আগে প্রতিষ্ঠিত জেলা কতটি? | check category: labelled date, but the code has no date operation |
| h126 | check | ১৯৭১ সালের আগে প্রতিষ্ঠিত বিশ্ববিদ্যালয় কতটি? | check category: labelled date, but the code has no date operation |
| h160 | check | sobcheye beshi cinema banano 5 jon director er nam ar sonkha dao | code cuts the answer with .head(n) but the question does not ask for the first n |
| h178 | check | protiti division er koyta union council ache? | check category: labelled groupby, but the code has no group operation |
| h184 | check | division onujayi upazila sonkha koto? | check category: labelled groupby, but the code has no group operation |