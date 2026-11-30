# Collecting answers by link

> Written for the pilot survey ([PROTOCOL.md](../pilot/PROTOCOL.md)) and the human-labelling form. It describes what the project does with the data. It is not legal advice.

By default both forms are single offline files: a person answers in their browser, downloads a small file and sends it to me. As an alternative, the same forms can be served as web pages that send the answers to a database table, so people only need a link.

## What happens when someone presses "Send my answers online"

| Step | What happens |
|---|---|
| 1 | The page (served by GitHub Pages) sends the answers from the person's browser to a Supabase project that I own. |
| 2 | The answers are stored in one table row with a random id. The form asks for no name, email or phone number. The labelling form asks for a nickname or initials. |
| 3 | The public key inside the page can only insert rows. It cannot read, change or delete anything ([the SQL](../collect/supabase_tables.sql)). Only I can read the table, with a secret key that stays on my machine. |
| 4 | I copy the rows to files on my machine (`collect/fetch_responses.py`), delete them from the table, and run the aggregation scripts. Only aggregate numbers are published. Free-text comments are never published. |

## What I cannot promise

- **Hosting logs.** GitHub Pages and Supabase are third parties and may log technical data such as IP addresses for a short time. I do not receive or use it.
- **Withdrawal.** Once sent, an answer carries no name, so I cannot tell which one is yours and cannot remove it afterwards. A person who changes their mind simply closes the page before pressing Send.
- **Spam.** Anyone who finds the page could send fake answers. The aggregation scripts reject invalid files, and the table rejects oversized or malformed rows, but a determined person could still add plausible fake rows. This is a small student pilot, not a secure ballot.
- **Public labels.** The rubric labels for the 36 hand-authored resumes are in the published dataset, so a person who looks them up is no longer an independent annotator. The invitation asks annotators not to.

## Running it

1. Create a free Supabase project and run [`collect/supabase_tables.sql`](../collect/supabase_tables.sql) once in its SQL editor.
2. Put the project URL and the **public** key in `collect/config.json` (git-ignored). The builders refuse any key that is not the public one.
3. `python pilot/build_survey.py .` and `python labeling/build_kit.py .` write the online pages to `docs/forms/`.
4. Set `SUPABASE_URL` and `SUPABASE_SERVICE_KEY` in the terminal and run `python collect/fetch_responses.py --delete-fetched`.

The data handling of the demo itself is described in [PRIVACY.md](PRIVACY.md).
