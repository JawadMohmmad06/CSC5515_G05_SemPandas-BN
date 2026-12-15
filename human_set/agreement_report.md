# Second-annotator agreement (SemPandas-BN-Human)

Sheet: `second_annotator_filled.xlsx` · items compared: **31** of 31

| Measure | n | Agreement | Cohen's κ (95% CI) | Reading |
|---|---|---|---|---|
| a · language form | 31 | 96.8% | 0.950 (0.84–1.00) | almost perfect |
| b · category | 31 | 96.8% | 0.962 (0.88–1.00) | almost perfect |
| c · judged valid | 31 | 100.0% valid | — (you marked all valid) | |
| d · their code gives your gold answer | 31 | 96.8% | — | differs 1, match 30 |

Kappa readings follow Landis & Koch (1977). For the report: κ ≥ 0.61 is usually called substantial agreement.

## Language form: confusion

| you \ annotator | bangla | banglish | mixed |
|---|---|---|---|
| **bangla** | 13 | 0 | 0 |
| **banglish** | 0 | 11 | 1 |
| **mixed** | 0 | 0 | 6 |

## Category: confusion

| you \ annotator | filter | groupby | pivot | date | string | join | multi-step |
|---|---|---|---|---|---|---|---|
| **filter** | 7 | 0 | 0 | 0 | 0 | 0 | 0 |
| **groupby** | 0 | 5 | 0 | 0 | 0 | 0 | 0 |
| **pivot** | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| **date** | 0 | 0 | 0 | 5 | 0 | 0 | 0 |
| **string** | 1 | 0 | 0 | 0 | 4 | 0 | 0 |
| **join** | 0 | 0 | 0 | 0 | 0 | 3 | 0 |
| **multi-step** | 0 | 0 | 0 | 0 | 0 | 0 | 4 |

## What to look at

Fix or drop questions the annotator called **ambiguous**. Where their code gives a different answer, decide who read the question correctly: if both readings are reasonable, the question is ambiguous — reword it. Label disagreements do not change your gold answers; mention them in the report.

| id | issue | question | detail |
|---|---|---|---|
| h089 | form banglish≠mixed | customer_type ar saree_type dhore total poriman er grid dao | saree_type     জামদানি  বালুচরি  সফট সিল্ক  সুতি তাঁত  হাফ সিল্ক | customer_type                       |
| h178 | their code: differs | protiti division er koyta union council ache? | Division | Barisal Division        352 | Chittagong Division     949 | Dhaka Division          885 | Khulna  |
| h279 | category string≠filter | ২০১০ সালে মালদ্বীপে কতজন পর্যটক এসেছিলেন? | np.float64(792000.0) |