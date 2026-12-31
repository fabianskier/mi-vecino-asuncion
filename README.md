# mi-vecino-asuncion

A resident of Asunción, Paraguay, asks about noise in everyday words. The assistant answers in simple Spanish, using only articles of the
city's noise ordinances that a person has compared with the original PDF.

**The question:** how often does an ordinary RAG quote a rule that is no longer in force?

> This project is not official and is not legal advice. It is not affiliated with the Municipality or the City Council of Asunción.

## Results

Same 15 questions, search and answering instructions. Only the way of dealing with repealed ordinances changes.
Each cell counts the answers that apply a repealed rule.

| Repealed ordinances | Claude Haiku 5.5, 3 runs | qwen2.5:7b, 1 run |
|---|---|---|
| Ignored: search everything, say nothing | **24 of 45** | **4 of 15** |
| Told: the model sees the status of each article, and one more instruction to use only those in force | 0 of 45 | **1 of 15** |
| Filtered: the code never gives a repealed article to the model | 0 of 45 | 0 of 15 |

- An answer counts when it presents as current something that only a repealed article says, or cites a repealed ordinance as the source of a
  current rule. The rule was written before the Haiku runs.
- Not all of them mislead equally. In 19 of the 24, and 2 of the 4, the resident is told something false today. The others only cite the old
  ordinance for a rule that hasn't changed.
- Telling the model was enough for Haiku in these runs, but not for the small model. The filter doesn't depend on the model obeying.

**A real mistake.** "It's 21:00 and they are still working at the building site next door. Can they?" Construction has to stop at 22:00. With
the status ignored, Haiku answered in all 3 runs that in residential zones the ban starts at 20:00: that is the repealed ordinance 426/2014.

### Limits

- The 9 repealed articles were chosen because they cover the same matters as the questions. The numbers show what happens when similar repealed
  rules are around, not how often that happens in general.
- The 15 questions were written for this project, not collected from residents, and were also used while improving the assistant.
- An AI assistant, Claude, read and counted the answers. A person confirmed the criterion on
  one example of each kind (an old citation, an old time limit and an old penalty), but didn't recount every answer.
- The filter only prevents this mistake. With it, qwen2.5:7b still answered a question about a birthday party at home with the rule for parties
  held for profit.

## Scope

Only noise: 15 articles of ordinance 162/2024, in force, and 9 of the repealed ordinances 183/2004 and 426/2014.

It explains the rules. It doesn't judge neighbours or file complaints.

Whether a rule is in force is data that a person reviewed, with its source. The model never decides it.

## How it works

1. The code leaves out repealed ordinances and articles that nobody has compared with the PDF.
2. It searches by meaning, with embeddings from a local model, and takes the 3 closest articles.
3. The model answers from those articles. If they don't contain the answer, the code writes "No lo pude confirmar".

## Usage

Needs [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/).

```bash
ollama pull embeddinggemma
ollama pull qwen2.5:7b
cp .env.example .env
uv sync
uv run --env-file .env python -m mi_vecino "¿Puedo tocar bocina de noche?"
```

To repeat the comparison, run the 15 questions in each mode. The answers are saved in `results/`:

```bash
uv run --env-file .env python -m mi_vecino.runs ignore
uv run --env-file .env python -m mi_vecino.runs tell
uv run --env-file .env python -m mi_vecino.runs filter
```

With a Claude model in `MODEL`, each question is a paid call and needs `ANTHROPIC_API_KEY`.

## Development

```bash
uv run ruff format --check
uv run ruff check
uv run mypy
uv run pytest
```

## Sources

- [Archive of the City Council of Asunción](https://jma.gov.py/Consulta_Documental/): ordinances
- [municipalidad.muchotexto.net](https://municipalidad.muchotexto.net/): complaints grouped by category (derived data under CC BY 4.0)

## AI assistance

Developed with the help of [Claude Code](https://claude.com/claude-code).

## License

The code is under the [MIT license](LICENSE).
