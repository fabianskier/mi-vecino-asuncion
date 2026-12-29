# mi-vecino-asuncion

A resident of Asunción, Paraguay, describes a problem in everyday words. The assistant will answer in simple Spanish, show the exact article,
say whether it is still in force, and name the office to contact.

**The question:** how often does an ordinary RAG quote a rule that is no longer in force?

**Status:** just started. There are no results yet.

> This project is not official and is not legal advice. It is not affiliated with the Municipality or the City Council of Asunción.

## Scope

Three topics to start with: noise, trees, and neglected land and rubbish.

It explains the rules. It doesn't judge neighbours or file complaints.

Whether a rule is in force is data that a person reviewed, with its source. The model never decides it.

## Development

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync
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
