# AI-Powered IT Helpdesk Agent

An AI-powered IT Helpdesk built with **Python, LlamaIndex, and Groq**, designed to support multiple agent orchestration patterns for automated IT support.

## Key Features

- **Multi-Agent Systems:** Specialized agents collaborate to solve IT issues.
- **Supervisor Pattern:** A central agent coordinates and delegates tasks.
- **Swarm Pattern:** Agents collaborate and hand off tasks dynamically.
- **RAG:** Retrieves relevant information from an IT knowledge base.
- **Ticket Management:** Creates support tickets and checks their status.

## Tech Stack

Python · LlamaIndex · Groq · Hugging Face

## Knowledge Base

35 IT troubleshooting documents across 8 categories, including networking, hardware, operating systems, cybersecurity, and software.

## Project Structure

```text
├── knowledge_base/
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

## Progress

- [x] Knowledge base preparation
- [x] Document loading and metadata extraction
- [x] Groq LLM connection
- [x] Embedding model setup
- [ ] RAG pipeline
- [ ] Agent orchestration patterns
- [ ] Ticket management tools
- [ ] Evaluation

## Goal

Build a flexible, modular IT helpdesk that explores different multi-agent collaboration and orchestration approaches to deliver reliable IT support.
