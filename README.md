# docsearch-mcp

A local [MCP](https://modelcontextprotocol.io) server that lets AI assistants such as Claude Desktop search your own PDF documents.

PDFs are parsed, chunked and embedded on your machine and stored in a single SQLite file. Your MCP client calls the search tools and writes the answer, citing file and page. This project never calls an LLM API, and after the embedding model has been downloaded nothing leaves your machine except what your MCP client sends to its own model: the search results it reads.

It was built for course material in Swedish and English, and searching across the two languages works: an English question can find a Swedish passage, and the other way around.

<!-- Demo GIF -->

## Example questions

- "What is the difference between 3NF and BCNF according to my database course?"
- "Summarize what the lectures say about pipelining, with page references."
- "Vad säger kursboken om transaktioner?"

## Features

- **Three retrieval strategies behind one interface:** keyword (FTS5 and BM25), vector (sqlite-vec) and hybrid (reciprocal rank fusion, the default)
- **Citations:** every result carries its file name and page, and chunks never cross a page boundary. Where a book prints its own page numbers, results give both the printed page and the PDF page, as in `book.pdf, p. 321, PDF p. 344`
- **Incremental ingestion:** unchanged files are skipped by content hash, changed files are re-indexed, and `--prune` removes deleted ones
- **PDF cleanup:** removes running headers, footers and page numbers, rejoins hyphenated words, and reads two-column papers column by column
- **Slide detection:** lecture slides get one chunk per page instead of being split by size
- **Runs on a laptop CPU:** embeddings use fastembed and ONNX Runtime, with no PyTorch

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF files] --> B[Discover and hash]
        B --> C[Parse pages]
        C --> D[Clean]
        D --> E[Chunk]
        E --> F[Embed]
    end
    F --> G[(SQLite: FTS5 + sqlite-vec)]
```

```mermaid
flowchart LR
    A[Claude Desktop] -- stdio --> B[MCP server]
    B --> C[search_documents]
    C --> D[Keyword retriever]
    C --> I[Embed query]
    I --> E[Vector retriever]
    D --> F[Reciprocal rank fusion]
    E --> F
    D --> G[(SQLite)]
    E --> G
    F --> H[Results with file and page]
    H --> A
```

The code is arranged so that extending it stays small:

| To add | Do this |
| --- | --- |
| A document format | Add a parser in `src/docsearch/ingest/parsers/` and list it in `PARSERS` |
| An MCP tool | Add a file in `src/docsearch/tools/` and list it in `TOOLS` |
| A retrieval strategy | Implement the `Retriever` protocol, add a member to `Strategy` and add it to `build_retriever` |

All queries live in `store/repository.py`, and tool handlers use only the retrieval and repository layers.

## Setup

Requires Python 3.12 or newer. [uv](https://docs.astral.sh/uv/) installs everything, including Python if needed. The Python in use must be able to load SQLite extensions, and docsearch stops with a clear message if it cannot. A Python installed with `uv python install` can.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/KalleStalhandske/docsearch-mcp.git
cd docsearch-mcp
uv sync
```

Index your documents. The first run downloads the embedding model, about 1 GB.

```bash
uv run docsearch ingest ~/courses
```

Search from the command line, without any MCP client:

```bash
uv run docsearch search "Vad är en transaktion?"
uv run docsearch search "BCNF" --strategy keyword -k 3 --document databases
uv run docsearch stats
```

Only index documents you have the right to use.

### Trying it with the demo corpus

This downloads a few openly licensed PDFs into the git-ignored `demo_corpus/` folder. They are listed [below](#demo-corpus).

```bash
uv run python scripts/download_demo_corpus.py
uv run docsearch ingest demo_corpus
uv run docsearch search "How can a retriever store token embeddings with less space?"
```

## Connecting to Claude Desktop

Run `docsearch ingest` first, because the server never downloads the model itself. Then edit the Claude Desktop configuration file and restart Claude Desktop. Use absolute paths, since uv is often not on the `PATH` that desktop apps see.

### macOS and Linux

Run `which uv` to find the path, which starts with `/home/<user>/` on Linux. On macOS the file is `~/Library/Application Support/Claude/claude_desktop_config.json`. On Linux, use the configuration file of your MCP client.

```json
{
  "mcpServers": {
    "docsearch": {
      "command": "/Users/<user>/.local/bin/uv",
      "args": ["--directory", "/path/to/docsearch-mcp", "run", "docsearch", "serve"]
    }
  }
}
```

### Windows with WSL

The project lives in WSL, and Claude Desktop starts it through `wsl.exe`. The file is `%APPDATA%\Claude\claude_desktop_config.json`.

```json
{
  "mcpServers": {
    "docsearch": {
      "command": "wsl.exe",
      "args": [
        "-d", "Debian", "--",
        "/home/<user>/.local/bin/uv",
        "--directory", "/home/<user>/path/to/docsearch-mcp",
        "run", "docsearch", "serve"
      ]
    }
  }
}
```

Replace `Debian` with your distribution, as listed by `wsl.exe -l`. PDFs on the Windows side are reachable from WSL, for example `uv run docsearch ingest /mnt/c/Users/<user>/Documents/courses`.

Environment variables set in the Claude Desktop configuration do not cross into WSL unless they are listed in `WSLENV`. It is simpler to add flags after `serve`, for example `"serve", "--data-dir", "/home/<user>/docsearch-data"`.

Use the same `--data-dir` and `--model` for `ingest`, `search` and `serve`, since the index and the model cache both live in the data directory. The data directory must be an absolute path or start with `~`.

### What the client gets

| Name | Kind | Purpose |
| --- | --- | --- |
| `search_documents` | Tool | Search with `query`, and optionally `k` (default 6, maximum 20), `document` and `strategy` |
| `list_documents` | Tool | List indexed documents with title, page count, chunk count and ingestion time |
| `get_page` | Tool | Read the full cleaned text of one page, given its PDF page number |
| `ask_documents` | Prompt | Answer only from the documents, cite every claim, and retry with rephrased or translated queries |

## Command line

| Command | Purpose |
| --- | --- |
| `docsearch ingest <path>` | Index a file or a directory, recursively |
| `docsearch ingest <path> --prune` | Also remove documents under this path whose files no longer exist |
| `docsearch ingest <path> --rebuild` | Delete the whole index first, including documents outside this path |
| `docsearch search "<query>"` | Search, with the same formatting and validation as the MCP tool |
| `docsearch stats` | Show what the index contains |
| `docsearch serve` | Run the MCP server over stdio |

Progress goes to stderr and results to stdout. `ingest` exits with status 1 if any file failed.

## Configuration

Command line flags take precedence over environment variables.

| Environment variable | Flag | Default |
| --- | --- | --- |
| `DOCSEARCH_DATA_DIR` | `--data-dir` | `$XDG_DATA_HOME/docsearch`, or `~/.local/share/docsearch` |
| `DOCSEARCH_MODEL` | `--model` | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` |
| `DOCSEARCH_CHUNK_SIZE` | `--chunk-size` (`ingest`) | `1000` characters |
| `DOCSEARCH_CHUNK_OVERLAP` | `--chunk-overlap` (`ingest`) | `150` characters |

The database and the model cache are both stored in the data directory, never in the repository.

**After changing the model or the chunk settings, run `docsearch ingest <path> --rebuild`.** The index records both and refuses to ingest with different ones, since mixing them would rank documents inconsistently. `docsearch stats` shows the recorded values. An index created before chunk settings were recorded takes on the current ones at its next ingest.

## Design decisions

### Why hybrid search

Keyword search finds exact terms such as `BCNF` that embeddings blur together, but misses paraphrases and other languages. Vector search does the opposite. Reciprocal rank fusion merges the two ranked lists using only ranks, since BM25 scores and cosine similarities are not comparable.

### Why SQLite

A personal document collection does not need a database server. One file holds the text, the keyword index and the vectors, so a document's chunks and vectors are replaced in a single transaction, and there is nothing to run or keep in sync. On the 104-page demo corpus, a search takes a few hundredths of a second.

### Why fastembed

fastembed runs models on ONNX Runtime, avoiding the large PyTorch dependency, which suits a tool installed on a laptop for one person's documents.

### Why this embedding model

The default must handle Swedish and English together, and be supported by fastembed:

| Model | Dimensions | Size | Input limit | Query/passage prefixes |
| --- | --- | --- | --- | --- |
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 | 0.22 GB | 128 tokens | No |
| **`sentence-transformers/paraphrase-multilingual-mpnet-base-v2`** | 768 | 1.0 GB | 512 tokens | No |
| `intfloat/multilingual-e5-large` | 1024 | 2.24 GB | 512 tokens | Required |

MiniLM is the lightest, but 1000 characters of prose came to about 225 tokens when measured, so its 128-token limit would cut off much of a typical chunk, leaving the rest visible only to keyword search. E5 is designed for retrieval but is heavy for a laptop. The mpnet model fits whole chunks and lists Swedish among its languages.

Measured with this model on a 20-thread CPU: ingesting the 104-page demo corpus took about 75 seconds, loading the model for the first search took under 4 seconds, and later searches took about 0.03 seconds. Peak memory during embedding was about 2 GB.

E5-large can be selected with `DOCSEARCH_MODEL`, and its prefixes are applied automatically. Prefixes are defined for that model only, so other fastembed models that expect them will run with lower quality.

### Chunking

Text is split at paragraph boundaries, then sentences, then whitespace, with overlap between chunks. A numbered section, example or exercise heading, such as "7.5.1 Pipelined Datapath" or "Example 7.3", starts a new chunk and stays with the text after it, so a worked example is not left as the tail of a chunk about something else. Chunks never cross a page boundary, which keeps every citation exact, and `get_page` provides the surrounding text when a passage is cut off. Documents with a median of 500 characters or fewer per page count as slides, and each page stays whole unless it is too long to embed.

### Starting quickly

MCP clients wait for the server to initialize, so slow imports are deferred and the model loads on the first vector search. Over `wsl.exe`, initialization took about 1.3 seconds. The server never downloads a model, so starting Claude Desktop cannot trigger a 1 GB download.

## Limitations

- **Text-based PDFs only.** There is no OCR in this version. Documents without any extractable text are reported at ingestion and listed as such.
- **Cross-language results rank best with vector search.** The keyword side of hybrid search only matches words in the query's language, so same-language hits can outrank a better passage in another language. The `ask_documents` prompt therefore tells the model to also search with a translated query.
- **Reading order follows the order stored in the PDF.** This reads two-column papers correctly, but a file storing its text in another order is read in that order. Figures and tables often extract poorly, and sideways text is reduced to a run of words.
- **Printed page numbers are read from headers and footers** when the PDF does not store page labels. A number is used only when nearby pages carry numbers that rise in step with it, so pages without one, such as chapter openers, are cited by their PDF page alone. `get_page` takes the PDF page number, not the printed one.
- **Header and footer removal is heuristic.** Headers that change with each chapter stay in the text. A heading numbered exactly like the pages, such as one "Uppgift N" per page, is removed like a page number.
- **Hyphenation is best effort.** A lowercase compound broken at a line end, such as `write-` / `ahead`, is joined into one word unless the document uses the hyphenated form elsewhere and never the joined one.
- **A document's identity is its path.** A moved file is indexed again as a new document, and the old entry stays until `--prune` is run. To protect against an unmounted drive, `--prune` removes nothing when the path has no documents left, so clear an emptied folder by pruning from a parent folder or with `--rebuild`. Symlinked subdirectories are not followed, and on case-insensitive mounts such as `/mnt/c`, different casing of a path counts as a different document.
- **`--rebuild` deletes before it re-ingests.** It first checks that the path contains documents and that the model loads, but a failure after that leaves a partial index. Run the rebuild again to recover.

## Development

```bash
uv sync
uv run ruff check
uv run ruff format --check
uv run mypy
uv run pytest
```

Tests use a fake embedder, generate their PDFs at runtime, and do not access the network. Two optional tests use the real model and may download it:

```bash
uv run pytest -m integration --no-cov
```

## Demo corpus

`scripts/download_demo_corpus.py` downloads these documents. They are not part of this repository, and their licenses apply to them.

| Document | Author | Language | License | Source |
| --- | --- | --- | --- | --- |
| ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction | Santhanam et al. | English | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [arXiv:2112.01488](https://arxiv.org/abs/2112.01488) |
| Benchmarking and Building Long-Context Retrieval Models with LoCo and M2-BERT | Saad-Falcon et al. | English | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [arXiv:2402.07440](https://arxiv.org/abs/2402.07440) |
| Vägledning för utlämnande av forskningsdata med personuppgifter | Swedish National Data Service | Swedish | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [Zenodo 6352658](https://doi.org/10.5281/zenodo.6352658) |
| DMPs for PhD-students using DMPonline: slides from two webinars (first webinar) | Philipson | Swedish | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [Zenodo 1494143](https://doi.org/10.5281/zenodo.1494143) |

## Roadmap

- Retrieval evaluation harness with a labeled question set, reporting recall@k and MRR per strategy
- Cross-encoder reranking
- Answer faithfulness evaluation
- More formats: Markdown and DOCX
- OCR for scanned PDFs

## License

[MIT](LICENSE)
