# SemPandas-BN: How to add human test questions

Dec 15, 2026 · online version: https://claude.ai/artifact/7nQHSTxJ4D1Z3tKW5GdJfY

## Before you start

You will write 300 questions about 30 tables, each with the pandas code that gives the correct answer. Together they make SemPandas-BN-Human, the final test that shows whether the model works on questions real people write.

| Target | Minimum |
| --- | --- |
| Total questions | 300 |
| Bangla (Bengali script only) | 100 |
| Banglish (romanized Bangla only) | 100 |
| Mixed (both scripts in one question) | 60 |
| Each category: filter, groupby, pivot, date, string, join, multi-step | 25 |
| Tables, on topics not used in training | about 30 |
| Checked by a second annotator | 30 (10%) |

Three rules hold for every question:

- **You write it yourself.** No AI may write, rephrase or translate a test question or its code.
- **It has one correct answer.** If a question could mean two things, rewrite it until it can't.
- **It is only for testing.** The human set is never used to train the model; otherwise the test score means nothing.

## Open the tool

Double-click **Start Question Builder.command** in the project folder (`nlp cloude`). A browser tab opens at `http://127.0.0.1:7861`. Keep the black Terminal window open while you work; closing it stops the tool.

The first time, macOS may block the file. Right-click it, choose **Open**, then **Open** again.

The screen has three columns:

| Column | What it holds |
| --- | --- |
| Left: Tables | Your tables, the table library, upload, and a preview of the selected table with clickable column names |
| Middle: New question | Question box, language form, category, gold code editor, Run and Save buttons, notes |
| Right: Progress | Counters for every quota, the Export button, and the list of saved questions |

Everything saves to the `human_set/` folder as you go. You can stop at any time and continue later.

## Step 1: Add tables

Add about 30 tables before you write many questions, so your questions spread across topics. Plan about 10 questions per table.

**From the table library (fastest):**

1. Click **Choose from table library**.
2. Filter by **All**, **Real**, **Synthetic** or **Not added**, and look at each table's preview.
3. Click **Add** on the tables you want. They appear in your table list on the left.

The library has 29 tables, all on topics that are not in the training data, and none hold real personal data.

| Kind | Count | Examples | Licence |
| --- | --- | --- | --- |
| Real | 14 | Districts, divisions, cities, universities, rivers, national parks, tall buildings, power stations, Bangladeshi films; World Bank South Asia health, education, economy, digital access, environment | Wikipedia CC BY-SA 4.0, World Bank CC BY 4.0: cite both in your report |
| Synthetic | 15 | TCB beneficiaries, brick kilns, Ramadan bazar prices, courier parcels, coaching center, flat rent, poultry farm, blood donation, flood relief, launch tickets, Tangail saree, mobile repair, mosque donations, gym, union digital center | Own data, fake values |

Synthetic values are random, so a few combinations look odd (for example chicken priced per litre). Don't write questions that depend on those.

**Uploading your own file:**

1. Type the table's topic in **Topic of your own table**, for example `hospital pharmacy stock`.
2. Click **Upload my own** and choose an `.xlsx`, `.xls` or `.csv` file. Every sheet becomes its own table.
3. Click **See the 30 training topics** first and avoid them (bKash, exam results, garments, cricket, restaurant sales and so on).
4. Remove names, NIDs and phone numbers of real people before uploading.

**Removing a table:** click the **×** next to it. This only works while the table has no saved questions.

## Step 2: Write and save one question

1. **Pick a table** in the left column. Its columns and first 15 rows appear below it.
2. **Type the question** in the question box, in your own words.
3. **Check the language form.** The tool suggests it from the letters you typed: Bengali letters only = Bangla, Latin letters only = Banglish, both = Mixed. Click another button to change it.
4. **Pick one category** (see the cheat sheet below for what each means).
5. **Write the gold code.** The table is already loaded as `df`. Put the final answer in a variable called `result`. Click a column name to insert `df['column']`; click a cell in the preview to insert its value.
6. **Run it** with **⌘↵** (or the Run button). A green box shows the answer; check it is really the right answer.
7. Tick **row order matters** only when the question asks for a ranking or a sorted list.
8. **Save** with **⌘S**. The question and code clear, and the table and category stay, ready for the next question.

| Shortcut | Action |
| --- | --- |
| ⌘↵ | Run the code |
| ⌘S | Save the question |
| Alt+1 / Alt+2 / Alt+3 | Set form to Bangla / Banglish / Mixed |

**Worked example** on the library table `syn_ramadan_bazar`:

- Question: `Karwan Bazar e chholar gor dam koto?`
- Form: Banglish (suggested automatically). Category: filter.
- Gold code:

```python
result = df[(df['bazar'] == 'Karwan Bazar') & (df['পণ্য'] == 'ছোলা')]['dam_taka'].mean().round(1)
```

Run shows one number. Check it looks reasonable, then save. Dates in every table are text in the form `YYYY-MM-DD`, so compare them as text: `df['tarikh'] >= '2025-03-20'`.

## Writing good questions

Ask what a real shopkeeper, officer or student would ask about the table, in the words they would use.

- **One answer only.** "Sobcheye boro district?" is unclear (by area or by population?). Write "Area hishebe sobcheye boro district kon ta?"
- **Use values that exist.** Look at the preview before naming a district, product or brand.
- **Type Banglish the way people really type it.** Mix spellings across questions: koto / kto, jonmo / jormo, kon ta / konta. Don't standardize.
- **Vary the wording.** Don't reuse one sentence pattern with different values; the duplicate warning will flag near-copies.
- **Don't name columns exactly** in every question. People say "dam", not `dam_taka`.
- **Keep the answer non-empty.** A filter that matches no rows can't be saved.

The examples below only show the style. They were written for this guide, so **do not copy them into your test set**: every saved question must be your own.

| Category | What it tests | Style example (do not reuse) |
| --- | --- | --- |
| filter | Rows matching conditions | Samsung er koyta phone er display vanga? |
| groupby | A total or average per group | প্রতিটি বাজারে গড়ে ছোলার দাম কত? |
| pivot | Two groupings in a grid | brand ar problem onujayi koyta job, ekta table e dekhao |
| date | Months, ranges, newest, oldest | March er second half e kon bazar e murgir dam beshi chilo? |
| string | Text inside a value, spelling, prefixes | যেসব university-র নামে "Science" আছে সেগুলো কোন division-এ? |
| join | The table merged with a summary of itself | kon kon job er parts_cost oi brand er average er cheye beshi? |
| multi-step | Two or more steps chained | jei technician er average ready_days sobcheye kom, tar mot parts_cost koto? |

Only one table is loaded as `df`, the same as in the model's evaluation. So a **join** question merges the table with a summary built from it: for example, each brand's average cost merged back onto every repair job, then compared.

## Pandas cheat sheet for gold code

Every snippet below runs on the library table `syn_mobile_repair`. `pd` and `np` are available; reading or writing files is blocked.

**filter**: count or list rows that match conditions. Wrap each condition in brackets and join them with `&` (and) or `|` (or).

```python
result = df[(df['brand'] == 'Samsung') & (df['problem'] == 'Display vanga')].shape[0]
```

**groupby**: one value per group.

```python
result = df.groupby('technician')['service_charge'].mean().round(1)
```

**pivot**: counts or totals in a grid of two groupings.

```python
result = pd.crosstab(df['brand'], df['problem'])
# totals instead of counts:
# result = df.pivot_table(index='brand', columns='problem', values='parts_cost', aggfunc='sum')
```

**date**: dates are text `YYYY-MM-DD`, so slice or compare them as text.

```python
result = df[df['receive_date'].str[:7] == '2025-03']['parts_cost'].sum()   # March 2025
result = df.sort_values('receive_date').iloc[-1]['job_no']                # newest job
```

**string**: search inside text values.

```python
result = df[df['problem'].str.contains('charg', case=False)]['brand'].value_counts()
```

**join**: merge the table with a summary of itself.

```python
avg = df.groupby('brand', as_index=False)['parts_cost'].mean().rename(columns={'parts_cost': 'brand_avg'})
m = df.merge(avg, on='brand')
result = m[m['parts_cost'] > m['brand_avg']]['job_no'].tolist()
```

**multi-step**: use one answer to find the next.

```python
best = df.groupby('technician')['ready_days'].mean().idxmin()
result = df[df['technician'] == best]['parts_cost'].sum()
```

Don't round, or round to at least 1 decimal: the evaluation accepts answers within 0.1%, so rounding an average of 45.6 to 46 would count a correct model answer as wrong. For a ranking ("top 5"), use `.nlargest(5, 'column')` and tick **row order matters**.

## Checks and fixing mistakes

The tool checks every question before it saves.

| You see | Meaning | What to do |
| --- | --- | --- |
| Red **Error** box after Run | The code crashed | Read the last line of the error; often a misspelled column or value |
| Amber **Runs, but the result is empty / trivial** | The answer is empty, zero rows or blank | Fix the filter value, or change the question; it can't be saved like this |
| Amber **Very similar to: h012** | The question is a near-copy of a saved one (with %) | Reword it, or ask something different |
| Red **These topics are training topics** in Progress | A table's topic matches a training topic | Remove that table and use another topic |

**Edit a saved question:** click it in **Saved questions** on the right. A yellow bar says *Editing h0xx*; change anything and press ⌘S to update it. Click **cancel** to stop editing.

**Delete a saved question:** open it as above and click **delete** in the yellow bar.

**Watch the Progress panel.** Each bar turns green with a tick when its quota is met. Check the language-form and category bars every 30 questions and steer toward whatever is lowest.

## Export and the second annotator

Click **Export files** in the Progress panel whenever you want a copy; it is safe to export many times. It writes into `human_set/`:

| File | What it is | Who uses it |
| --- | --- | --- |
| `human.jsonl` | Every question with its gold code and gold answer, ready for the evaluation | The evaluation run (`evaluate.py --human`) |
| `human_set_<date>.xlsx` | All questions in a readable spreadsheet | You, your teammates, the appendix of the report |
| `second_annotator_sheet.xlsx` | 30 questions (10%), picked evenly across forms and categories, **without your code** | Your second annotator |

**Second annotator, step by step:**

1. Export once you have all 300 questions, so the sample covers the whole set.
2. Send only `second_annotator_sheet.xlsx` and the matching table files from `human_set/tables/`. Don't send `human.jsonl` or your code.
3. They fill four columns for each question on their own: **a** language form, **b** category, **c** valid or ambiguous, **d** their own pandas code.
4. Agreement between you and them (Cohen's kappa) is computed from columns a to c; their code in column d is run and compared with your gold answer.
5. When the filled sheet comes back, save it (for example as `human_set/second_annotator_filled.xlsx`) and run:

```bash
.venv/bin/python sempandas_bn/agreement.py --sheet human_set/second_annotator_filled.xlsx
```

It writes `human_set/agreement_report.md` with:
- kappa and % agreement, with 95% confidence intervals, for language form and category;
- the share of questions the annotator judged valid;
- how often their code gives your gold answer;
- a table of the questions to look at.

Fix or drop any question they call ambiguous, or where their code gives a different but reasonable answer. Then re-export.

The 10% sample stays the same as long as you don't add or delete questions or change a question's language form. If you do any of those after sending the sheet, the next export picks a different sample, so keep the copy you sent. The script compares by question id, so it still works with the old sheet. If you reword a question after sending, the script warns you that the annotator saw the old wording.

**The human set is for testing only.** It is never added to training data, and the model never sees it before evaluation. Train on the synthetic teacher data only.

## Suggested schedule

At 2 to 3 minutes per question, 300 questions take 10 to 15 hours. Five sessions of about 60 questions work well; short breaks keep the wording varied.

- [ ] Session 1: add all ~30 tables, then write 60 questions (2 per table)
- [ ] Session 2: 60 more, aiming at the lowest category bars
- [ ] Session 3: 60 more, with extra Mixed questions (the smallest quota, but easy to forget)
- [ ] Session 4: 60 more, filling pivot, join and multi-step to 25 each
- [ ] Session 5: the last 60, then check every bar is green and export
- [ ] Send the second annotator sheet

## Troubleshooting

| Problem | Fix |
| --- | --- |
| The page won't load | The Terminal window was closed. Double-click **Start Question Builder.command** again |
| Terminal says *Address already in use* | The tool is already running in another window. Use that one, or close it and start again |
| macOS says the file can't be opened | Right-click the file, choose **Open**, then **Open** again |
| A column name has spaces or Bangla letters | Click the column name in the left panel; it inserts the exact spelling |
| Save shows a red message under the code | The message names what's missing: the question, form, category, a table, or code that runs with a non-empty answer |
| You saved a question by mistake | Click it in **Saved questions**, then **delete** |
