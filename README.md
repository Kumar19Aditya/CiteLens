# CiteLens

Agentic, grounded Q&A over very long documents.
FastAPI · MongoDB (pages, chunks, images, sessions, memory) · Qdrant (hybrid vectors) · BGE-M3 (dense + sparse, multilingual) · Groq (gpt-oss with Qwen as fallback and vision model).

## Setup

Needs Python 3.12, a MongoDB database, a Qdrant cluster and a Groq API key.

```bash
git clone https://github.com/Kumar19Aditya/CiteLens.git
cd CiteLens
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # then fill in your own values
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The web app is at http://localhost:8000 and the API docs at http://localhost:8000/docs. The first run downloads BGE-M3 (about 2.3 GB).

**Secrets** live only in `.env`, which is never committed. On a host, set the same names as environment variables.

**Before hosting publicly:** there is no login yet. Anyone who can open the URL can read, upload and delete documents. Keep it private or put authentication in front of it.

## Share a demo with GitHub Codespaces

1. GitHub > Settings > Codespaces > Secrets: add `MONGODB_URI`, `QDRANT_URL`, `QDRANT_API_KEY`, `GROQ_API_KEY` and `APP_PASSWORD` (12+ characters), with access to this repository.
2. Create a Codespace with at least 8 GB of memory and run `bash deploy/codespace.sh`, or `bash deploy/codespace.sh --public` for no sign-in (then `APP_PASSWORD` is not needed).
3. Allow the address it prints in MongoDB Atlas, then make port 8000 public in the Ports tab.

The demo uses its own database (`citelens_demo`). Everyone who can open it shares it and can upload and delete there. Set the port back to private when you are done.

## Deploy to Cloudflare

Frontend and backend run together in one container, behind a password. Needs the Workers Paid plan, Docker running, and Node 22.12 or newer.

```bash
npm install          # once
npm run deploy       # every time
```

`npm run deploy` builds the image, deploys it and uploads the secrets from `.env` (including `APP_PASSWORD`). The first run opens the browser to log in to Cloudflare.

- **MongoDB Atlas:** Cloudflare does not document fixed outgoing IP addresses, so Network Access must allow `0.0.0.0/0`. Use a strong, unique database password.
- **Sleep:** the container stops after 20 idle minutes and the next visit wakes it. Unfinished document processing resumes then.
- **Limits:** uploads up to 95 MB. Size and idle time are set at the top of `deploy/worker.js`.

## Frontend

FastAPI serves the web UI from `frontend/` at http://localhost:8000/. It's plain JavaScript (ES modules), so there's no build step. Edit a file and refresh the page.

| File | What it does |
|---|---|
| `js/app.js` | App shell: routing, projects, sessions, topbar, composer, polling |
| `js/pages.js` | Home, Projects, Project and Documents pages; cards are updated in place |
| `js/uploads.js` | Centered upload dialog: progress, run in background, cancel |
| `js/chat.js` | Chat thread: live drafts, Stop, checked answers, clickable citations, interactive proofread view |
| `js/intro.js` | Opening animation: once per browser tab, skippable, off when the system asks for reduced motion |
| `js/viewer.js` | Document viewer: page render with highlighted source boxes, chunk-map overlay, extracted text, images, info/TOC |
| `js/api.js` | REST client plus SSE client for `/chat/stream` |
| `js/markdown.js` | Safe markdown renderer (escapes input first) |
| `js/ui.js` | Icons, toasts, modals, helpers |
| `css/styles.css` | Dark and light themes, responsive layout; respects reduced-motion settings |

To host the UI on another origin, set `window.ASK_AI_API = "http://api-host:8000"` before `app.js` loads.

## Processing pipeline (`POST /documents`, runs in background)

1. The original file is stored in GridFS (or on local disk), and identical files are de-duplicated by sha256. Supported: PDF, XPS, EPUB, TXT, and images.
2. **Page-wise extraction (PyMuPDF):** layout blocks with bounding boxes, font size and bold flag; tables become markdown; embedded images (deduplicated by xref) are stored with their bbox; every page is rendered to a JPEG.
3. **OCR for scanned pages:** Tesseract if it is installed, otherwise the Groq vision model transcribes the page.
4. **Advanced chunking** (`services/chunking.py`):
   - removes repeated headers, footers and page numbers;
   - detects headings (font size, bold, PDF outline) and builds a section breadcrumb;
   - packs whole sentences up to about 350 tokens with sentence-level overlap;
   - keeps tables whole (or splits them by row, repeating the header);
   - adds a contextual header (document title and section) to the text that gets embedded;
   - stores a per-page union bbox plus the individual block rects for highlighting.
5. **BGE-M3** produces dense (1024-d) and sparse lexical vectors in a single pass. They are written to one Qdrant collection, filtered by `doc_id`.
6. A short **document profile** (title, language, topics, summary) is generated for the router.

Progress is visible at `GET /documents/{id}/status`. A server restart resumes any document that was interrupted.

## Audio and video

Upload a recording (MP4, MOV, MKV, WebM, MP3, WAV, M4A and more, up to `MAX_MEDIA_UPLOAD_MB`) like any document. When the answer is in it, the player opens at that moment and plays.

- **Transcription:** ffmpeg extracts the sound and Groq Whisper (`TRANSCRIBE_MODELS`) writes it down with word times. When Groq's hourly limit is reached, processing waits and then continues. The audio is sent to Groq.
- **Playback:** files browsers can't play are converted to MP4 or M4A. `GET /documents/{id}/media` supports seeking; `GET /documents/{id}/transcript` returns the timed text.
- **Times:** "What is said at 2:15?" and "Play 3 minutes 20 seconds" go straight to that moment.
- **Names:** Whisper may misspell names. A name in the question is matched to one that *sounds the same*, and the answer says so. Similar but different names (prednisone / prednisolone) are never matched.
- **Text in videos:** signs, slides, lists and captions are read on this machine (RapidOCR from the Docling environment), without using Groq. Every name is searchable with its time. At most `MAX_SCREEN_READS` (300) pictures per video are read, spread over its length; `READ_SCREEN_TEXT=false` turns it off. It reads Latin and Chinese letters; other scripts, such as Hindi, are not read yet.
- **Not finished yet:** when a video has not been looked at completely, an answer such as "not found" says so.
- **Pictures in videos:** after a video is ready, its distinct pictures (slides, diagrams, screens) are described by the vision model in the background, so "Where does it show a neuron diagram?" finds them even when nobody talks about them. "What is shown at 2:15?" looks at the exact frame. At most `MAX_VIDEO_PICTURES` (40) per video; on longer ones the longest-shown pictures from every part are used. Set `DESCRIBE_VIDEO=false` to turn it off.

ffmpeg is used from the system, or from the `imageio-ffmpeg` package.

## Live answers

Answers appear while they are being written, marked **Checking…**. `draft` events carry the whole text so far. After the check the label becomes **Verified** and the sources appear; if unsupported statements were removed, a note says how many. **Stop** ends the answer, and its text is kept as "Stopped, not checked" and not used as context later.

## Clarifying questions

If a question doesn't say which drug, product or group it means, and the sources give four or more different answers, the assistant asks "Which one?" with choices taken from the document. It asks at most once. Send `"clarify": false` to turn this off.

## Long documents

Documents longer than `DOCLING_ALL_UNDER_PAGES` (40) use Docling only on pages that look like they hold tables, columns or scans; plain text pages use PyMuPDF. Set it to 0 to run Docling on every page.

## Agentic chat (`POST /sessions/{id}/chat`, or `/chat/stream` for SSE step events)

The **router** works in two stages. Regex rules come first: page numbers, keywords, and a fallback that works with no LLM at all. Then a fast LLM (JSON mode) sees the document profiles and recent history, and returns the intent, pages, a standalone rewritten query and search queries.

| Intent | How it is answered |
|---|---|
| `page_content` | Page text comes straight from MongoDB, with no vector search. "Exact text of page N" is returned verbatim with no LLM call. |
| `contextual` | Multi-query hybrid search (dense + sparse, RRF), expanded with neighbouring chunks (small-to-big). The answer must cite sources (`[S1]`), then a verifier LLM checks it and it is regenerated once if any claim is unsupported. |
| `out_of_context` | Rejected. Two safety nets: retrieval can overrule a wrong rejection, and a low relevance score rejects even if the router says "contextual". |
| `summary` | Pages are batched and summarised in parallel through the fallback chain (map), then merged hierarchically (reduce). Map results are cached, so repeats and resumes are cheap. The response is **not stored** in memory. |
| `translation` | Pages are translated in parallel and cached per page and language. Can also translate the previous answer. Not stored in memory. |
| `chat_history` | Answered from MongoDB messages only: a deterministic list of questions, or an LLM over the transcript. |
| `image_qa` | The page's embedded images plus the page render go to the Groq VLM. If no page is given, the right page is found by search. |
| `proofread` | Spelling and grammar are checked page-wise in parallel. Each issue is located to its block bbox, and issues whose text isn't on the page are discarded. |

**"Never fails":**
- Every LLM call walks a model chain and puts a model on cooldown after a 429, using Groq's retry-after. If every model is cooling down, it waits instead of erroring.
- Requests stay under free-tier TPM limits (`CONTEXT_TOKEN_BUDGET`, `MAP_BATCH_TOKENS`).
- If the LLMs are completely unavailable, you still get a result: retrieved passages, verbatim page text, or extractive summaries.

**Memory:**
- Every question is stored. Answers are stored except for summary and translation.
- The last turns are used to resolve references like "what about the second one?".
- Long sessions are folded into a rolling `memory_summary` on the session.

## Docling extraction and confidence boxes

Docling reads text, tables, reading order and scanned pages (OCR). It runs as a separate process from its own environment:

```powershell
python -m venv .venv-docling
.venv-docling\Scripts\pip install -r requirements-docling.txt
```

If it is missing, crashes or stalls, pages keep the PyMuPDF extraction (scans go to the vision model). Set `EXTRACTION_ENGINE=pymupdf` to turn it off; `DOCLING_OCR_LANGS` sets the OCR languages. Documents uploaded before this need "Process again".

Each cited chunk has a confidence: how closely it matches the question (`services/confidence.py`), not the probability that the answer is right.

```
GET /documents/{id}/pages/{n}/annotations?question=...   boxes + confidence (JSON)
GET /documents/{id}/pages/{n}/annotated?question=...     page image with red boxes
```

## Projects

A document or session either belongs to one project or is global (`project_id: null`). A session can use its own project's documents plus all global ones, never another project's. This is enforced by the API and again when a question is answered.

```
POST   /projects {name, description?, color?}   · GET /projects · GET/PATCH /projects/{id}
DELETE /projects/{id}?delete_contents=false     contents become global unless true
POST   /documents?project_id=...                upload into a project (omit for global)
GET    /documents?scope=all|global|project|available&project_id=...
PATCH  /documents/{id} {project_id|null}        move
POST   /documents/{id}/cancel                   stop processing and discard
POST   /sessions {name, project_id?, doc_ids}
```

## Main endpoints (prefix `/api/v1`)

```
POST   /documents                       upload (multipart "file")
GET    /documents | /documents/{id} | /documents/{id}/status
DELETE /documents/{id}                  removes Mongo + Qdrant + files
POST   /documents/{id}/reprocess
GET    /documents/{id}/file             original
GET    /documents/{id}/pages            page-wise text
GET    /documents/{id}/pages/{n}        text + blocks(bbox) + images
GET    /documents/{id}/pages/{n}/image  page render
GET    /documents/{id}/pages/{n}/chunks chunks with bboxes
GET    /documents/{id}/images · /images/{image_id}
POST   /sessions {name, doc_ids}        · GET/PATCH/DELETE /sessions/{id}
POST   /sessions/{id}/documents {doc_ids} · DELETE /sessions/{id}/documents/{doc_id}
GET    /sessions/{id}/messages          · DELETE (clear memory)
POST   /sessions/{id}/chat {question, doc_ids?, target_language?, intent?}
POST   /sessions/{id}/chat/stream       SSE: step / route / progress / draft / final
POST   /sessions/{id}/chat/stop         stop the answer being written
```

The chat response includes `answer`, `intent`, `citations` (doc, pages, bboxes, snippet), `grounded`, `warnings`, `data` (structured results such as proofreading issues), `route` and `models`.

## Notes
- MongoDB Atlas free tier is 512 MB. Page renders take roughly 100–200 KB each, so for big corpora set `STORAGE_BACKEND=local`.
- Pin `transformers<4.50` while torch is below 2.6. Newer versions refuse to load BGE-M3's `.bin` weights on older torch.
- All tunables are in `app/config.py` and can be overridden in `.env`.
