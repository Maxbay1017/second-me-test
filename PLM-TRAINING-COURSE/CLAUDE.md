# CLAUDE.md

This file provides guidance to Claude Code when working with this project.

## Project Overview

PLM-TRAINING-COURSE is a 7-day course to replicate the Second Me backend core functionality. By the end of the week, you will be able to train a dialogue-capable PLM Agent (terminal-based).

## Architecture

The course is divided into 7 days, each building on the previous one:

| Day | Topic | Core Function |
|-----|-------|---------------|
| Day 1 | Environment + L0 | Flask API, Document Upload, L0 Insight Extraction |
| Day 2 | L1 - Biography | User Biography Generation, Clustering |
| Day 3 | L1 - Topics/Shades | Topic Extraction, Personality Shade Analysis |
| Day 4 | Data Pipeline | Training Data (Context/Preference/SelfQA/Diversity) |
| Day 5 | Model Fine-tuning | LoRA/SFT/DPO Training, GGUF Conversion |
| Day 6 | Chat System | Chat Service, Prompt Builder, Knowledge Retrieval |
| Day 7 | Pipeline Integration | End-to-end Pipeline + Terminal Agent |

## Tech Stack

- **Package Manager**: uv
- **Web Framework**: Flask
- **LLM Integration**: OpenAI SDK, LangChain
- **Vector Database**: ChromaDB
- **Embeddings**: sentence-transformers
- **Model Training**: transformers, peft, trl
- **Model Inference**: llama.cpp

## Development Commands

```bash
# Install dependencies
cd PLM-TRAINING-COURSE
uv sync

# Run Pipeline
uv run python -m day7.scripts.run_pipeline --docs ./sample_documents

# Run Terminal Agent
uv run python -m day7.terminal_agent

# Run API Service
uv run python -m day6.app

# Run specific day
uv run python -m day1.app
uv run python -m day2.app
uv run python -m day3.app
uv run python -m day4.app
uv run python -m day5.app
```

## Key Paths

- Entry: `day7/terminal_agent.py` (Terminal PLM Agent)
- Pipeline: `day7/pipeline.py` (Full pipeline)
- API: `day6/app.py` (Day 6 API service)
- Config: `pyproject.toml` (uv configuration)

## Important Notes

1. **API Key**: Requires OPENAI_API_KEY environment variable
2. **GPU**: Day 5 training requires GPU (8GB+ VRAM recommended)
3. **Model**: Base model needed (recommended: phi-2 or Qwen-0.5B)
4. **Order**: Must follow days sequentially - later days depend on earlier code
5. **uv**: This project uses uv for dependency management (not poetry)

## Code Structure

Each day follows a similar structure:
```
day{N}/
├── src/
│   └── day{N}/
│       ├── __init__.py
│       ├── app.py              # Flask entry
│       ├── config.py           # Configuration
│       ├── models.py           # Data models
│       ├── routes/             # API routes
│       └── services/          # Business logic
└── tests/
    └── test_*.py
```

## Environment Variables

Required in `.env`:
```
OPENAI_API_KEY=your-api-key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
EMBEDDING_MODEL=all-MiniLM-L6-v2
```

## Dependencies

Main dependencies from `pyproject.toml`:
- flask>=3.0.0
- openai>=1.50.0
- langchain>=0.3.0
- sentence-transformers>=3.0.0
- chromadb>=0.4.22
- tiktoken>=0.8.0
- transformers>=4.47.0
- torch>=2.5.0
- peft>=0.14.0
- trl>=0.13.0
- llama-cpp-python>=0.2.0
