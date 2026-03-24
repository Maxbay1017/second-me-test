# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Second Me is an open-source AI identity infrastructure that lets users create their own "AI self" - a locally trained and hosted AI that preserves their identity and context. The project implements a Hierarchical Memory Modeling (HMM) pipeline for training AI personas.

## Architecture

### Services
- **Frontend** (`lpm_frontend/`): Next.js 14 app with TypeScript, Tailwind CSS, Zustand state management
- **Backend** (`lpm_kernel/`): Flask API with SQLAlchemy, ChromaDB, and langchain
- Both run in Docker containers (defined in `docker-compose.yml` / `docker-compose-gpu.yml`)

### Hierarchical Memory Pipeline (L0 → L1 → L2)
The core AI training pipeline processes user data through three levels:

- **L0** (`lpm_kernel/L0/`): Bio generation - extracts identity/persona from user documents
- **L1** (`lpm_kernel/L1/`): Topic/brief generation from bio
- **L2** (`lpm_kernel/L2/`): Full training pipeline
  - `data_pipeline/`: Training data processing
  - `dpo/`: Direct Preference Optimization training
  - `gguf-py/`: GGUF model format conversion
  - `mlx_training/`: Apple Silicon MLX training support
  - `train.py`: Main training script

### API Structure (`lpm_kernel/api/domains/`)
- `documents/`: Document processing and chunking
- `health/`: Health check endpoints
- `kernel/`, `kernel2/`: Core kernel services
- `memories/`: Memory management
- `space/`: Shared space/context management
- `trainprocess/`: Training job management
- `upload/`: File upload handling
- `user_llm_config/`: LLM configuration

### Other Components
- `mcp/`: Model Context Protocol integration
- `integrate/`: WeChat bot integration
- `lpm_kernel/common/`: Shared utilities (database, logging)
- `lpm_kernel/database/`: Database models and migrations

## Development Commands

```bash
# Local development
make setup              # Complete installation
make start              # Start all services locally
make stop               # Stop services
make restart            # Restart all services
make restart-backend    # Restart only backend

# Docker development
make docker-up          # Build and start Docker containers
make docker-down        # Stop Docker containers
make docker-restart-backend      # Full backend rebuild and restart
make docker-restart-backend-fast # Fast restart (preserves llama.cpp build)
make docker-check-cuda  # Check CUDA support in containers
make docker-use-gpu     # Switch to GPU configuration
make docker-use-cpu     # Switch to CPU-only configuration

# Code quality
make test               # Run pytest tests
make format             # Format code with ruff
make lint               # Lint with ruff
make all                # Run format, lint, and test

# Direct commands
poetry install          # Install Python dependencies
poetry run pytest tests # Run a specific test
```

## Key Technologies

**Frontend**: Next.js 14, React 18, TypeScript, Tailwind CSS, Zustand, Ant Design, Framer Motion

**Backend**: Flask, SQLAlchemy (async), ChromaDB, langchain, sentence-transformers, tiktoken

**Training**: PyTorch, transformers, PEFT, TRL, GGUF, MLX (Apple Silicon)

**Infrastructure**: Docker, SQLite (default), alembic migrations, llama.cpp

## Important Paths

- Backend entry: `lpm_kernel/app.py`
- API routes: `lpm_kernel/api/domains/<domain>/<domain>_routes.py`
- Database models: `lpm_kernel/database/`
- Training scripts: `lpm_kernel/L2/train.py`
- Environment config: `.env`
- Docker files: `Dockerfile.backend`, `Dockerfile.backend.cuda`, `Dockerfile.backend.apple`

## Platform Detection

The Makefile auto-detects:
- Windows (sets `WINDOWS=1`)
- Apple Silicon (sets `APPLE_SILICON=1`, uses `Dockerfile.backend.apple`)
- GPU availability (via `.gpu_selected` flag file)
