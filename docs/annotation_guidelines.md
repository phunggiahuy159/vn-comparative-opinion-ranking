# Annotation guidelines: comparative opinions (gold set)

**Purpose.** These labels become the human gold set for comparative extraction. They replace the 14B "silver" reference when the
report measures the extractors' accuracy and their direction-error rate ε.

**Effort.** 364 sentences (300 buyer reviews, 64 press articles). Expect about 2–3 hours per annotator.

## Workflow

1. Run `.venv/bin/python src/gold_kit.py make --annotators A B`. This creates `data/gold_sheet_A.csv` and `data/gold_sheet_B.csv`.
   - The sheets are git-ignored, because they quote crawled text. Do not commit them or share them publicly.
2. Each annotator fills their own sheet in Excel or Google Sheets.
   - Work alone and do not look at the other sheet.
   - Do not look at any model output first.
3. Run `.venv/bin/python src/gold_kit.py load --sheets data/gold_sheet_A.csv data/gold_sheet_B.csv`.
   - This prints Cohen's κ and lists the sentences where you disagree.
4. Discuss each disagreement and write `A` or `B` in the `final` column of either sheet. Run `load` again.
   - This writes `results/gold_comparisons.jsonl`, which holds labels only and is safe to commit.
5. Score the extractors against the gold set:

   ```
   .venv/bin/python src/extractor_agreement.py --ref results/gold_comparisons.jsonl --out results/extractor_gold.json \
       --sys rules=data/silver_sample.jsonl:rule_tuples 3B=results/silver_3b.jsonl 7B=results/silver_7b.jsonl 14B=results/silver_14b.jsonl
   ```

## What to label

Label only **pairwise** comparisons: one entity is better than, worse than, or equal to another named entity.
A sentence can hold up to five comparisons. Use slots `c1_…` to `c5_…`; if a sentence holds more, add a note.

| Column | Value |
|---|---|
| `subject` | The first entity, as written (`A50`, `iphone 15`). Write `THIS` when the subject is implicit: the reviewed phone, or the phone in the article's title. |
| `object` | The other entity, as written. This can be a phone, a brand (`samsung`, `ss`), or "my old phone" (`máy cũ`). Required. |
| `aspect` | One of SCREEN, CAMERA, FEATURES, BATTERY, PERFORMANCE, STORAGE, DESIGN, PRICE, GENERAL, SER&ACC. Use GENERAL for the phone as a whole. |
| `label` | `COM+`: the subject is better. `COM-`: the subject is worse. `EQL`: they are equal. |

### Rules

- **Direction follows quality, not the word "hơn".**
  - *"máy nóng hơn con A50"* means THIS runs hotter, which is worse: `COM-` on PERFORMANCE.
  - *"pin không trâu bằng A50"* means THIS is worse: `COM-` on BATTERY.
- **Price:** "more expensive" is `COM-` on PRICE, and "cheaper" is `COM+`.
- **Do not label superlatives without an object** (*"camera đẹp nhất"*), statements about a single phone, or comparisons with
  expectations or price tiers (*"ngon trong tầm giá"*). Leave the row empty.
- **One comparison over several aspects** (*"màn hình và pin đều hơn A50"*) becomes one slot per aspect.
- **Questions and hypotheticals** (*"có hơn A50 không?"*) get no label.
- **Press articles:** the title phone is `THIS`. Specification differences count as comparisons only when the writer evaluates them.
  - *"pin 5.000 mAh so với 4.500 mAh của bản cũ"*: label it only if the writer says which is better.
- **When in doubt**, leave the slot empty and write a short reason in `note`.
- **Comparisons with the phone's own price** (*"đáng tiền so với giá"*) get no label. The LLM prompt asks for them, but they
  never link to a catalogue phone and are dropped before ranking.
- **What this gold set measures.** A record has four fields (subject, object, aspect, label). It scores pair, aspect and
  direction, but not the comparative predicate, so it cannot measure full quintuple extraction.
- **Agreement.** Two annotators agree on a sentence only if they give the same comparisons: same pair, same aspect and
  same winner. Any other difference needs a decision in the `final` column before the gold file is written.

### Examples (constructed)

| Sentence | subject | object | aspect | label |
|---|---|---|---|---|
| Chụp đêm đẹp hơn hẳn con Redmi cũ của mình | THIS | Redmi cũ | CAMERA | COM+ |
| Hiệu năng ngang ngửa S23 nhưng giá rẻ hơn nhiều | THIS / THIS | S23 / S23 | PERFORMANCE / PRICE | EQL / COM+ |
| Pin tụt nhanh hơn iPhone 13 | THIS | iPhone 13 | BATTERY | COM- |
| Camera đẹp nhất phân khúc | (none) | | | |
