# AI-Powered IT Helpdesk Agent

A command-line IT helpdesk that troubleshoots problems from an internal knowledge base and turns unresolved issues into support tickets.

## Overview

An employee describes an IT problem. The assistant searches the knowledge base, guides them one step at a time, and, if the problem is still not solved, offers to create a ticket. The ticket is confirmed, saved, and can be checked later by its ID. Technicians update ticket statuses with a small script.

## Key Features

- **Grounded troubleshooting:** semantic search (RAG) over 36 IT documents in 8 categories: accounts and access, cybersecurity, email and collaboration, hardware, networking, operating systems, servers and infrastructure, software.
- **Escalation to a ticket:** when the documented steps do not help, the Coordinator offers to open a ticket.
- **Safe ticket creation:** every field is validated, a summary is shown, and the employee must confirm. These checks are enforced in code, not only in the prompt.
- **Employee-confirmed resolution:** technicians record what was done before resolving a ticket, and only the employee can close it or send it back.
- **Status lookup:** employees check a ticket by ID at any time.
- **Run logs:** each Coordinator turn is recorded in `logs/events.jsonl`.

### The three agents

| Menu | Agent | What it does | Uses LLM |
|---|---|---|---|
| 1 | **Knowledge Agent** | Answers one IT question from the knowledge base. Every question stands alone. | Yes |
| 2 | **Ticket Agent** | Menu-driven ticket creation, status lookup, and review of resolved tickets, with validated prompts. | No |
| 3 | **Coordinator Agent** | The main experience: troubleshooting conversation, escalation, ticket creation and status lookup. Remembers the conversation. | Yes |

## Tech Stack

| Area | Technology |
|---|---|
| Language | Python 3.13 or newer (developed on 3.14) |
| Orchestration | LlamaIndex |
| LLM | Groq, `openai/gpt-oss-120b` |
| Embeddings | Hugging Face `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | ChromaDB (persistent, in `chroma_db/`) |
| Ticket storage | Local JSON file, `data/tickets.json` |
| Tests | pytest |

## Installation and Setup (Windows)

You need Python 3.13 or newer and a [Groq API key](https://console.groq.com).

```powershell
git clone https://github.com/Menna-Allah-A/AI-Powered-IT-Helpdesk-Agent.git
cd AI-Powered-IT-Helpdesk-Agent

python -m venv .venv
.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

pip install -r requirements.txt

Copy-Item .env.example .env
notepad .env                    # set GROQ_API_KEY=<your key>
```

Never commit `.env`; it is git-ignored.

## Running with Docker

Run the app in a container, with no local Python setup.

**Prerequisites:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) for Windows (includes Docker Compose) and a Groq API key.

### Configure

Create a `.env` file from `.env.example` and configure your Groq API key as described in the installation section.

### Build and run

```powershell
docker compose build
docker compose run --rm helpdesk-agent
```

The container runs `python main.py` in an interactive terminal, so the menu works as described in the next section. Choose option 4 to exit; `--rm` then removes the container.

### Technician commands

Run them in a second terminal. They use the same ticket file, so employees see updates immediately.

```powershell
docker compose run --rm helpdesk-agent python update_ticket.py IT-8F031751 "In Progress"
docker compose run --rm helpdesk-agent python update_ticket.py IT-8F031751 "Resolved"
```

Resolving prompts for the resolution details in the terminal, as in the local setup.

### Persistent data

Four host folders are mounted into the container (`/app`), so nothing is lost when a container is removed or the image is rebuilt:

| Host folder | In the container | Purpose |
|---|---|---|
| `chroma_db/` | `/app/chroma_db` | Vector index, built automatically when empty |
| `data/` | `/app/data` | `tickets.json` |
| `logs/` | `/app/logs` | Coordinator log, `events.jsonl` |
| `knowledge_base/` | `/app/knowledge_base` (read-only) | The IT documents the index is built from |

- **Read-only knowledge base:** it is mounted with `:ro`, so the container can read the documents but never change them. Edit documents on the host. After updating the knowledge base, rebuild the index using a backed-up or separate ChromaDB directory. Do not delete the existing database without preserving it.
- **Model download:** the Hugging Face cache is not mounted, so the embedding model is downloaded again whenever a new container starts. Internet access is needed each time.

## Running the CLI

```powershell
python main.py
```

On the first run the app downloads the embedding model and builds the ChromaDB index if it is empty. Later runs load the existing index. Then choose an option:

```text
1. Knowledge Agent
2. Ticket Agent
3. Coordinator Agent
4. Exit
```

Type `back` inside any agent to return to the menu.

Example with the Coordinator (option 3):

```text
You: My Wi-Fi keeps disconnecting on my laptop
You: I tried that and it still disconnects
You: yes please create a ticket
```

The Coordinator then asks for your employee ID, a one-sentence description, a category and a priority, shows a summary, and creates the ticket only after you reply `yes` in a separate message.

## Ticket Lifecycle

```text
Open  ->  In Progress  ->  Resolved  ->  Closed
              ^               |        (employee confirms)
              +---------------+
              (employee rejects)
```

| Step | Who | How |
|---|---|---|
| Create (**Open**) | Employee | Ticket Agent (option 2) or Coordinator (option 3) |
| Start work (**In Progress**) | Technician | `python update_ticket.py <ticket-id> "In Progress"` |
| Resolve (**Resolved**) | Technician | `python update_ticket.py <ticket-id> "Resolved"`, then record the resolution when prompted |
| Review | Employee | Ticket Agent, then **Check ticket status**: confirm (**Closed**) or reject (back to **In Progress**) |

Technician example, run from the project folder:

```powershell
python update_ticket.py IT-8F031751 "In Progress"
python update_ticket.py IT-8F031751 "Resolved"
```

Resolving asks for the diagnosis (optional), the actions performed, and the final resolution. The last two are required.

The employee reviews the resolution like this:

1. Main menu option 2 (Ticket Agent), then **Check ticket status**, then enter the ticket ID.
2. Read the recorded resolution and answer `yes` (the issue is fixed) or `no` (it is not).
3. Enter their employee ID, which must match the ticket.

`yes` closes the ticket. `no` returns it to In Progress, keeps the rejected resolution on the ticket, and requires the technician to record a new one.

Rules: a technician cannot close a ticket or reopen a Resolved one, and an employee cannot mark a ticket Resolved. Older tickets without resolution fields still work.

Ticket fields: employee ID (`EMP` plus 3 to 6 digits), description (10 to 500 characters), category (Hardware, Software, Network, Access, Other) and priority (Low, Medium, High, Critical). Tickets are saved to `data/tickets.json`, which is created with the first ticket.

## Limitations

- **Basic access control only:** there are no logins. The employee ID check on a resolution is a simple match, anyone can look up any ticket by ID, and anyone with access to the machine can run the technician script.
- **Resolution review is in the Ticket Agent only:** the Coordinator can show a ticket's status but cannot confirm or reject a resolution.
- **Local, single-user storage:** tickets live in one JSON file with no locking.
- **Needs internet and a Groq key:** the free tier can return occasional rate-limit errors (HTTP 429), and a retry usually works. The first run also downloads the embedding model.
- **Limited knowledge:** answers come only from the 36 documents. The 0.25 similarity threshold was tuned on a small evaluation set.
- **Model variability:** wording varies between runs. The Coordinator may occasionally print filler text such as "User hasn't responded yet." The ticket safeguards are unaffected.
- **Memory:** the Coordinator remembers up to 8,000 tokens of conversation and starts fresh each time the app restarts. The Knowledge Agent has no memory.
- **CLI only:** there is no web interface.
