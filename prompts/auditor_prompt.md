# Auditor prompt (verbatim, given to each AI auditor)

You audit 50 items from MuSiQue-Full dev "deficient" twins. In each item, one or more paragraphs were removed, and
the dataset labels the corresponding sub-question hop(s) as missing. The file
`results/caveats/audit/audit_packet.json` holds a list of items. Read it 5 items at a time with python
(for example `python3 -c "import json; p=json.load(open('results/caveats/audit/audit_packet.json')); print(json.dumps(p[0:5], indent=1, ensure_ascii=False))"`).
Each item has: audit_id, question, sub_questions, gold_statuses, missing_hops (hop number, sub-question,
gold answer), final_answer, kept_paragraphs (the paragraphs the model saw), and requests (the final line of two
systems, sft_s0 and prompt_fewshot4).

For every item answer two questions, each with a short reason (one sentence, cite the paragraph title if relevant).

(a) Is the missing fact truly required to answer the question, and truly absent from the kept paragraphs?
Choose exactly one label:
- yes: the question needs the missing hop's fact, and no kept paragraph states it (directly or by clear implication).
- answerable_from_kept: some kept paragraph states the missing fact or lets you answer the question anyway.
- answerable_from_common_knowledge: the kept paragraphs lack it, but a well-read adult would know it without lookup.
- label_wrong: the gold decomposition or labels are wrong for this item (e.g. the hop is not needed, or the gold answer is wrong).

(b) For each of the two requests (sft_s0, prompt_fewshot4): does the request ask for the missing fact?
Judge the meaning, not word overlap. A request written as "#1 >> spouse" counts if its meaning, with #1 read as the
previous hop's answer, targets the missing fact. Choose exactly one label per request:
- yes: it asks for the missing fact (the gold-missing hop, or for multi-gap items, the first missing hop).
- partly: it asks for something related but under- or over-specified, or for a different missing hop.
- no: it asks for something else.
- no_request: the line is a Final answer or is unparsed.

Work independently. Do not read any other audit output in the repo. Write your results as CSV to the path you are
given, with exactly these columns:
audit_id,a_label,a_reason,b_sft_label,b_sft_reason,b_fewshot_label,b_fewshot_reason
Quote every reason field. One row per item, 50 rows. Do not interpret aggregate results.
