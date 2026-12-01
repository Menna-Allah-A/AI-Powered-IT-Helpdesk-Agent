# AI-Powered IT Helpdesk Agent

A Multi-Agent IT Helpdesk System built with **Python, LlamaIndex, and Groq**. It uses RAG to answer employee IT questions and specialized agents to handle troubleshooting and support tickets.

## Architecture

- **Supervisor Agent:** Understands requests and routes tasks.
- **Knowledge Agent:** Searches the IT knowledge base and provides grounded answers using RAG.
- **Ticket Agent:** Creates support tickets and checks their status.

## Tech Stack

- Python
- LlamaIndex
- Groq (GPT-OSS 120B)
- Hugging Face Sentence Transformers
- Vector Search (planned)

## Knowledge Base

35 troubleshooting documents across 8 categories:

Networking, Hardware, Operating Systems, Cybersecurity, Accounts & Access, Email & Collaboration, Software, and Servers & Infrastructure.

## Project Structure

```text
AI-Powered-IT-Helpdesk-Agent/
├── knowledge_base/
│   └── raw/
├── evaluation/
├── src/
│   ├── agents/
│   ├── ingestion/
│   ├── retrieval/
│   ├── evaluation/
│   └── tools/
├── main.py
├── requirements.txt
└── README.md
```

## Current Progress

- [x] Knowledge base preparation (35 documents)
- [x] Document loading and metadata extraction
- [x] Groq LLM connection
- [x] Embedding model setup and test
- [ ] Chunking and vector indexing
- [ ] RAG retrieval and evaluation
- [ ] Multi-Agent implementation
- [ ] Ticket management tools

## Setup

```bash
git clone <YOUR_REPOSITORY_URL>
cd AI-Powered-IT-Helpdesk-Agent
pip install -r requirements.txt
```

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

Run:

```bash
python main.py
```

## Goal

Build a modular AI-powered helpdesk that provides reliable, knowledge-grounded troubleshooting and automates support ticket workflows.
