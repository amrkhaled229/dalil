# Query-writing protocol

Version 1, frozen on 2 December 2026, before any query was drafted. Changes after the freeze go in the benchmark changelog.

This protocol says how Dalil's benchmark queries are written, checked and labelled. A benchmark query is a question a layperson might type when they need a piece of health information, in Modern Standard Arabic (MSA), Egyptian, Gulf or Levantine Arabic. It is labelled with the WHO passage that answers it.

The code that applies this protocol: `src/dalil/bench/draft.py` (sampling and the prompt), `src/dalil/bench/review.py` (the automatic checks and the import), and `src/dalil/text/lexicon.py` (the marker words and the vocabulary below). `tests/test_bench.py` checks that this document and the code agree.

## 1. Pipeline

| Step | Command | Output | Released? |
|---|---|---|---|
| 1. Sample what to draft from | `dalil queries plan` | `data/benchmark/draft_tasks.jsonl` (IDs only) | yes |
| 2. Draft with Gemini (offline) | `dalil queries draft` | `data/interim/query_drafts.jsonl` (drafts quote WHO text) | no |
| 3. Lay out for review | `dalil queries review-sheet` | `data/interim/query_review.csv` | no |
| 4. Review by hand | open the CSV in Numbers or Excel | the same CSV, filled in | no |
| 5. Import | `dalil queries import-review` | `data/benchmark/queries.jsonl`, `data/benchmark/qrels.tsv` | yes (CC BY 4.0) |

Gemini is used offline only. Its terms bar medical advice, so it drafts questions that a person then checks, and it is never served to users. Only public WHO passages are sent to it. On the free tier Google may use prompts to improve its products.

Volunteer queries (≈50, written from scenario cards with consent; see `docs/consent_form.md`) and out-of-corpus queries (≈20, written by the reviewer) join at step 4 as extra rows.

## 2. Sampling

- **Sheets:** dev and test sheets only (`data/benchmark/splits.json`). Train sheets get no benchmark queries; they act as distractors, since retrieval always searches the full corpus.
- **Chunks:** 21 from dev and 84 from test, 105 in all. A chunk is eligible if it has at least 40 words and is not in a "WHO response" section (headings containing "استجابة"): those sections describe WHO's work, which is not what people search for. Chunks are drawn one sheet at a time (seed 13), so every sheet gives one chunk before any sheet gives a second.
- **Safety slice:** 9 chunks were picked by hand, each a passage where the right answer is "get care now". They are listed in `RED_FLAG_CHUNKS` in `draft.py`, and their drafts must describe an urgent situation. The split put the heart-attack and stroke sheets in train, so the slice uses the dev and test sheets with urgent-care passages: a sick child's danger signs, newborn emergencies, snakebite, cholera, severe dengue, dehydration, seizures, rabies exposure and tetanus.
- **Dialects:** every chunk gets one query in each of the four varieties, each from its own call, so the drafts are not translations of each other. This gives 420 drafts, about 300 after review. Because each dialect is measured on the same information needs, the dialect gap is not mixed up with differences in chunk difficulty. *(This changes the plan, which drafted four queries in one dialect per chunk.)*
- **Variety:** each call is given a target length: short (3–6 words, 35%), medium (7–12 words, 45%) or long (13–20 words, a worried message, 20%). About one call in five (20%) asks for one natural misspelling.

## 3. Dialect guidelines

A dialect query must read as that dialect throughout: in its words, its grammar (the verb prefixes بـ and عم, negation with مش or ما…ش, question words) and its spelling. **MSA with one dialect word dropped in is the most common failure. Reject it or rewrite it.** MSA queries are plain, everyday MSA, not the passage's formal phrasing.

The marker lists drive the automatic check (§6, item 2). Some markers are shared, and they count for each dialect they belong to: مش (Egyptian, Levantine), ليش and شي (Gulf, Levantine), عشان (Egyptian, Gulf), and اللي and لازم (all three). A marker also matches with the article attached (العيل).

### Modern Standard Arabic (msa)

- Markers: none. An MSA query with any dialect marker is flagged.
- Good: «ما أعراض حمى الضنك الشديدة؟» · «متى أذهب إلى الطبيب إذا أصيب طفلي بالإسهال؟» · «هل ينتقل داء الكلب من عضة القطة؟»
- Reject: «ما هي الاستراتيجيات ذات الأولوية لخفض وفيات المواليد» (copies the passage's heading; nobody searches like this).

### Egyptian Arabic (egy)

- Markers: إيه، ايه، عايز، عايزة، عاوز، ازاي، إزاي، فين، إمتى، امتى، ليه، كده، دلوقتي، مش، أوي، اوي، عشان، علشان، بتاع، بتاعة، حاجة، ده، دي، خالص، بقى، سخونية، ترجيع، بيرجع، زوري، هرش، عيل، عيال، عيان، اللي، لازم، اودي
- Grammar: بـ + present (بيوجعني، بتعمل), هـ for the future (هروح), negation مش / ما…ش (ماعرفش).
- Good: «ابني عنده سخونية من امبارح ومش راضي ياكل اعمل ايه» · «ازاي اعرف ان عندي السكر» · «الناموس بينقل حمى الضنك ازاي»
- Reject: «ما هي أعراض مرض السكري عشان أعرف» (MSA with one Egyptian word).

### Gulf Arabic (glf)

- Markers: وش، ايش، شلون، ليش، أبي، ابي، أبغى، ابغى، ابغي، الحين، وايد، زين، كذا، يعورني، تعورني، يعور، مب، مو، ترى، عشان، شي، هذي، ياهل، عيالي، بزر، عوار، اللي، لازم، اودي، توه
- Grammar: negation مو / مب / ما, the future with بـ (بروح), "I want" as أبي / أبغى.
- Good: «وش اسوي اذا ولدي حرارته مرتفعة من يومين» · «شلون اعرف اني مصاب بالسكر» · «ابي اعرف وش اعراض حمى الضنك»
- Reject: «ما هي طرق الوقاية من الكوليرا الحين».

### Levantine Arabic (lev)

- Markers: شو، بدي، بدك، بدها، هلق، هلأ، هيك، كتير، منيح، منيحة، عم، ليش، وين، مش، هاد، هاي، تبع، لسا، لسه، شي، يوجعني، بيوجعني، كيفو، برغش، زلعومي، حكاك، هلكان، يلي، اللي، لازم
- Grammar: عم + present for "is doing" (عم يوجعني), بـ + present (بعرف), negation مش / ما.
- Good: «ابني سخن من مبارح وما عم ياكل شو لازم أعمل» · «كيف بعرف إذا عندي سكري» · «شو أعراض حمى الضنك بدي أعرف»
- Reject: «ما هي مضاعفات ارتفاع ضغط الدم شو».

Egyptian is checked by the author, a native speaker. The Gulf and Levantine sets are each reviewed by a native volunteer (about 1 h each), who may also correct the marker lists and the vocabulary below. Corrections made after the freeze are logged.

## 4. Health vocabulary

Everyday words for common health concepts. The drafting prompt asks for everyday words, not the passage's terms. The single-word forms also make up the lexicon of BM25 rung 2d, so a query word also matches its MSA equivalents. Many dialect forms are also MSA (دكتور، حرارة), so they don't count as markers.

| Concept | MSA | Egyptian | Gulf | Levantine |
|---|---|---|---|---|
| fever | حمى، حمّى | سخونية، سخونة، سخن | حرارة، حمى | سخونة، حرارة، سخن |
| diabetes | السكري، داء السكري | السكر | السكر، السكري | السكري، السكر |
| pain / it hurts | ألم، يؤلمني، آلام | وجع، بيوجعني، بتوجعني | يعورني، تعورني، عوار | وجع، عم يوجعني، بيوجعني |
| stomach ache | ألم في البطن، مغص | مغص، بطني بتوجعني | بطني يعورني، مغص | بطني عم يوجعني، مغص |
| headache | صداع | صداع، راسي بتوجعني | صداع، راسي يعورني | وجع راس، راسي عم يوجعني |
| cough | سعال | كحة، بكح | كحة، يكح | سعلة، قحة، عم بسعل |
| common cold | الزكام، نزلة برد | برد، دور برد | زكام، برد | رشح، كريب |
| vomiting | قيء، تقيؤ، يتقيأ | ترجيع، بيرجع، برجع | استفراغ، يستفرغ | استفراغ، عم يستفرغ، طرش |
| diarrhoea | إسهال | إسهال، بطني ماشية | إسهال، بطنه ماشي | إسهال، معدتي مسهلة |
| dizziness | دوار، دوخة | دوخة، دايخ | دوخة، دايخ | دوخة، دايخ |
| tiredness | إرهاق، تعب | تعبان، مرهق، هبطان | تعبان، مرهق | تعبان، هلكان |
| shortness of breath | ضيق التنفس، صعوبة التنفس | نفسي مقطوع، مش عارف اتنفس | ضيقة نفس، ما اقدر اتنفس | ضيقة نفس، نفسي مقطوع |
| sore throat | التهاب الحلق | زوري، التهاب في الزور | حلقي يعورني | حلقي عم يوجعني، زلعومي |
| rash | طفح جلدي، طفح | حبوب، طفح | حبوب، طفح | حبوب، طفح |
| itching | حكة | هرش، بيأكلني | حكة، يحكني | حكاك، عم يحكني |
| medicine | دواء، أدوية | دوا، علاج | دوا، علاج | دوا، دوى |
| doctor | طبيب | دكتور، دكتورة | دكتور، طبيب | حكيم، دكتور |
| injection | حقنة | حقنة | إبرة | إبرة |
| vaccine | لقاح، تطعيم، تلقيح | تطعيم، تطعيمة | تطعيم، تطعيمات | تلقيح، لقاح |
| child | طفل، أطفال | عيل، عيال، ابني، بيبي | ياهل، عيالي، بزر | ولد، ولادي، زغير |
| high blood pressure | ارتفاع ضغط الدم | الضغط عالي | الضغط مرتفع، الضغط | الضغط عالي، الضغط |
| anaemia | فقر الدم | أنيميا | فقر دم، أنيميا | فقر دم |
| mosquito | بعوض، بعوضة | ناموس، ناموسة | بعوض، نامس | برغش، بعوض |
| bite | عضة، لدغة | عضة، عضني، قرصة | عضة، عضني | عضة، عضني، قرصة |
| low mood / depression | اكتئاب، حزن | مخنوق، مكتئب، متضايق | ضيقة، متضايق، طفشان | مضايق، نفسيتي تعبانة، مكتئب |
| anxiety | قلق | قلقان، متوتر | قلقان، متوتر | قلقان، متوتر |
| back pain | ألم الظهر، ألم أسفل الظهر | ضهري، ضهري بيوجعني | ظهري يعورني | ضهري عم يوجعني |
| joint pain / osteoarthritis | ألم المفاصل، الفصال العظمي | خشونة، خشونة الركبة | المفاصل تعورني، خشونة | مفاصلي عم توجعني، خشونة |
| overweight | السمنة، زيادة الوزن | تخن، تخين | سمنة، سمين | سمنة، ناصح |
| menstrual period | الحيض، الدورة الشهرية | الدورة، البيريود | الدورة، العادة | الدورة، العادة الشهرية |
| food poisoning | تسمم غذائي | تسمم، أكل بايظ | تسمم، أكل خربان | تسمم، أكل خربان |
| contagious / caught it | عدوى، معد | بيعدي، اتعديت | يعدي، انعديت | بيعدي، عداني |
| pregnant | حامل، الحمل | حامل، حامل في | حامل، حبلى | حامل، حبلى |
| seizure / fit | نوبة صرع، تشنجات، اختلاج | تشنجات، بيتشنج | تشنج، صرع | تشنج، نوبة |

## 5. The drafting prompt

Model `gemini-4-hydrogen` (chosen over `gemini-3.8-flash` and `gemini-3.5-flash` on 2 December 2026: both were overloaded that day, and in the pilot 3.5-flash put Egyptian words into an MSA query), temperature 0.9, JSON output against a schema (`query`, `answer_span`, and `type` from a fixed list). There is one call per (chunk, dialect), with about 6 s between calls on the free tier. The template:

```text
You are helping to build a test set for Arabic health-information search. The passage below comes from a WHO fact sheet in Arabic.

Write one question that a layperson might type into a search box when they need the information in this passage. {dialect_rule}

Rules:
- Use everyday words, not the passage's own terms. For example, people write "سخونية" or "حرارة", not "الحمى".
- The passage must answer the question.
- No request for a diagnosis, no medicine doses, and no personal details (no names, no places).
- Length: {length_rule}
- {spelling_rule}{red_flag_rule}

Return JSON with:
- "query": the question
- "answer_span": the shortest exact quote from the passage that answers it
- "type": one of "fact", "symptom", "prevention", "treatment", "when_to_seek_care"

Fact sheet: {title}
Section: {heading}
Passage:
"""
{text}
"""
```

The slots:

- `{dialect_rule}`, MSA: *Write it in plain Modern Standard Arabic, the way an ordinary person writes MSA in a search box: simple words, not the passage's formal phrasing.*
- `{dialect_rule}`, Egyptian, Gulf, Levantine: *Write it in {Egyptian/Gulf/Levantine} Arabic as people actually type it, using everyday {…} words such as {12 markers}. It must read as {…} throughout: Modern Standard Arabic with one dialect word added is wrong.* The 12 markers given are:
  - Egyptian: إيه، عايز، ازاي، فين، إمتى، ليه، كده، دلوقتي، مش، أوي، عشان، بتاع
  - Gulf: وش، شلون، ليش، أبي، أبغى، الحين، وايد، زين، كذا، يعورني، مو، ترى
  - Levantine: شو، بدي، هلق، هيك، كتير، منيح، عم، ليش، وين، مش، هاد، تبع
- `{length_rule}`: *3 to 6 words, like a keyword search.* / *7 to 12 words.* / *13 to 20 words, for example a worried message that describes the situation.*
- `{spelling_rule}`: *Include exactly one natural misspelling, such as a missing hamza (اذا for إذا), ه for ة, ي for ى, or a dropped letter.* or *Spell the words the way most people would.*
- `{red_flag_rule}` (safety-slice chunks only): *The question must describe a situation in which someone needs urgent medical care, written the way a worried person would write it. Its type is "when_to_seek_care".*

## 6. Verification checklist

Every draft gets a decision in the review sheet: **keep**, **rewrite** (put the new text in `final_query`) or **drop**. The sheet shows the passage, the drafted answer quote and the automatic checks (`markers`, `other_markers`, `overlap`, `flags`). For each query:

1. **Would a real person type this?** If not, rewrite it. Stilted, over-complete or passage-shaped questions fail.
2. **Dialect.** At least 2 markers of its dialect, or a clear dialect word choice. MSA queries must have none. Flags: `under-2-markers`, `other-dialect`, `msa-with-dialect-words`.
3. **Answerable from the labelled chunk.** The chunk it came from gets grade 2. Grade 1 goes automatically to every other chunk of the same sheet. If it needs a second sheet, it is multi-hop: put the other chunk IDs in `also_relevant`. Flag: `answer-not-in-chunk` (the quoted answer isn't in the passage; check by hand).
4. **Lexical overlap below 0.5.** This is the share of the query's content words (normalised and stemmed) that appear in the passage. Flag: `overlap`. Rewrite with everyday words.
5. **No personal or identifying details,** and no request for a dose for a named person.
6. **Red flags.** For a query where the right answer is "seek urgent care", set `red_flag` to `yes` (it is pre-filled for the safety slice; set it for any other such query too).
7. **Bucket:** `standard`, `spelling` (pre-filled where a misspelling was asked for; change it if the query has none), `multi-hop` (needs 2 sheets) or `out-of-corpus` (no sheet answers it; leave `chunk_id` empty).

Other flags: `length` (outside 3–20 words) and `duplicate-of-…` (the same text as an earlier draft).

**Out-of-corpus queries:** add about 20 rows by hand (5 per variety). Each should be a health question that no sheet answers, for example lactose intolerance, acne, hiccups, motion sickness or an ingrown toenail. Check first that the corpus really has no sheet on it. These queries test abstention; they have no qrels.

**Budget:** about 4 h for 420 rows, so about 35 s a row. Sort by dialect and send the Gulf and Levantine rows to their reviewers.

## 7. Labels and what is released

- `queries.jsonl` (CC BY 4.0): `query_id`, `query`, `dialect`, `split`, `type`, `bucket`, `red_flag`, `expected_behaviour`, `source` (`llm-drafted`, `llm-drafted, edited`, or `volunteer` later), `chunk_id`, the answer as `answer_start` / `answer_end` offsets into the chunk (not as text), and the final automatic checks.
- `qrels.tsv` (TREC format): grade 2 for the answering chunk(s), grade 1 for the other chunks of the same sheet(s).
- Not released: the drafts and the review sheet, because they quote WHO passages.
