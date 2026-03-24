#!/bin/bash
#
# Second-Me Ubuntu Native Setup Script (No Docker)
# 自动配置和启动 Second-Me 项目
#

set -e

VERSION="1.0.0"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
BOLD='\033[1m'
RESET='\033[0m'

# 日志函数
log_info() { echo -e "${BLUE}[INFO]${RESET} $1"; }
log_success() { echo -e "${GREEN}[SUCCESS]${RESET} $1"; }
log_warning() { echo -e "${YELLOW}[WARNING]${RESET} $1"; }
log_error() { echo -e "${RED}[ERROR]${RESET} $1"; }
log_step() { echo -e "${CYAN}[STEP]${RESET} $1"; }

# 显示标题
show_header() {
    echo ""
    echo -e "${CYAN}"
    echo ' ███████╗███████╗ ██████╗ ██████╗ ███╗   ██╗██████╗       ███╗   ███╗███████╗'
    echo ' ██╔════╝██╔════╝██╔════╝██╔═══██╗████╗  ██║██╔══██╗      ████╗ ████║██╔════╝'
    echo ' ███████╗█████╗  ██║     ██║   ██║██╔██╗ ██║██║  ██║█████╗██╔████╔██║█████╗  '
    echo ' ╚════██║██╔══╝  ██║     ██║   ██║██║╚██╗██║██║  ██║╚════╝██║╚██╔╝██║██╔══╝  '
    echo ' ███████║███████╗╚██████╗╚██████╔╝██║ ╚████║██████╔╝      ██║ ╚═╝ ██║███████╗'
    echo ' ╚══════╝╚══════╝ ╚═════╝ ╚═════╝ ╚═╝  ╚═══╝╚═════╝       ╚═╝     ╚═╝╚══════╝'
    echo -e "${RESET}"
    echo -e "${BOLD}Second-Me Ubuntu Native Setup Script v${VERSION}${RESET}"
    echo -e "${YELLOW}Project: https://github.com/mindverse/Second-Me${RESET}"
    echo ""
}

# 检查是否为 root 用户
check_root() {
    if [[ $EUID -eq 0 ]]; then
        log_warning "Running as root - will use sudo for system packages"
        SUDO_CMD=""
    else
        SUDO_CMD="sudo"
        log_info "Running as user - will use sudo for system packages"
    fi
}

# 检查系统
check_system() {
    log_step "Checking system requirements..."

    if [[ -f /etc/os-release ]]; then
        source /etc/os-release
        if [[ "$ID" != "ubuntu" && "$ID_LIKE" != *"ubuntu"* ]]; then
            log_warning "This script is designed for Ubuntu. Detected: $PRETTY_NAME"
            read -p "Continue anyway? (y/n) " -n 1 -r
            echo
            if [[ ! $REPLY =~ ^[Yy]$ ]]; then
                exit 1
            fi
        fi
        log_success "System: $PRETTY_NAME"
    fi

    # 检查架构
    ARCH=$(uname -m)
    log_info "Architecture: $ARCH"
}

# 安装系统依赖
install_system_deps() {
    log_step "Installing system dependencies..."

    $SUDO_CMD apt-get update

    DEPS=(
        python3.12 python3.12-venv python3.12-dev
        nodejs npm
        sqlite3 libsqlite3-dev
        cmake build-essential git unzip
        curl wget
    )

    for dep in "${DEPS[@]}"; do
        if dpkg -l | grep -q "^ii  $dep "; then
            log_info "  $dep already installed"
        else
            log_info "  Installing $dep..."
            $SUDO_CMD apt-get install -y "$dep" || log_warning "  Failed to install $dep"
        fi
    done

    log_success "System dependencies installed"
}

# 检查/安装 Poetry
check_poetry() {
    log_step "Checking Poetry..."

    if command -v poetry &> /dev/null; then
        log_success "Poetry already installed: $(poetry --version)"
    else
        log_info "Installing Poetry..."
        curl -sSL https://install.python-poetry.org | python3.12 -
        export PATH="$HOME/.local/bin:$PATH"
        source ~/.bashrc 2>/dev/null || true

        if command -v poetry &> /dev/null; then
            log_success "Poetry installed"
        else
            log_error "Poetry installation failed"
            exit 1
        fi
    fi

    # 确保 poetry 在 PATH 中
    export PATH="$HOME/.local/bin:$PATH"
}

# 检查 Python 版本
check_python() {
    log_step "Checking Python..."

    if command -v python3.12 &> /dev/null; then
        PYTHON_CMD=python3.12
    elif command -v python3 &> /dev/null; then
        PYTHON_CMD=python3
    else
        log_error "Python not found"
        exit 1
    fi

    VERSION=$($PYTHON_CMD --version)
    log_success "Python: $VERSION"

    # 配置 poetry 使用 python 3.12
    if command -v poetry &> /dev/null; then
        poetry env use python3.12 2>/dev/null || true
    fi
}

# 检查 Node.js 版本
check_nodejs() {
    log_step "Checking Node.js..."

    if command -v node &> /dev/null; then
        VERSION=$(node --version)
        log_success "Node.js: $VERSION"
    else
        log_error "Node.js not found"
        exit 1
    fi

    if command -v npm &> /dev/null; then
        log_info "npm: $(npm --version)"
    fi
}

# 安装 Python 依赖
install_python_deps() {
    log_step "Installing Python dependencies via Poetry..."

    cd "$PROJECT_ROOT"

    # 更新 lockfile
    log_info "Updating Poetry lockfile..."
    poetry lock --no-cache || {
        log_warning "Lock file update failed, trying with existing lock..."
        poetry lock --no-update --no-cache 2>/dev/null || true
    }

    # 安装依赖
    log_info "Installing dependencies..."
    poetry install --no-root --no-interaction || {
        log_error "Poetry install failed"
        exit 1
    }

    log_success "Python dependencies installed"
}

# 安装 graphrag
install_graphrag() {
    log_step "Installing graphrag..."

    cd "$PROJECT_ROOT"

    GRAPHRAG_TAR="dependencies/graphrag-1.2.1.dev27.tar.gz"
    GRAPHRAG_MODIFIED="dependencies/graphrag-modified.tar.gz"

    if [[ -f "$GRAPHRAG_MODIFIED" ]]; then
        log_info "Installing graphrag from modified tarball..."
        poetry run pip install --force-reinstall "$GRAPHRAG_MODIFIED" || {
            log_error "Failed to install graphrag from modified tarball"
            return 1
        }
    elif [[ -f "$GRAPHRAG_TAR" ]]; then
        log_info "Installing graphrag from tarball..."
        poetry run pip install --force-reinstall "$GRAPHRAG_TAR" || {
            log_error "Failed to install graphrag from tarball"
            return 1
        }
    else
        log_warning "graphrag tarball not found in dependencies/"
        log_info "Trying to install from PyPI..."
        poetry run pip install graphrag || {
            log_warning "Failed to install from PyPI, graphrag may need manual installation"
        }
    fi

    log_success "graphrag installation completed"
}

# 构建 llama.cpp
build_llama() {
    log_step "Building llama.cpp..."

    cd "$PROJECT_ROOT"

    # 检查 llama.cpp 目录
    if [[ -d "llama.cpp" ]]; then
        log_info "llama.cpp directory already exists"

        if [[ -f "llama.cpp/build/bin/llama-server" ]]; then
            log_success "llama-server already built, skipping build"
            return 0
        fi
    fi

    # 检查 zip 文件
    LLAMA_ZIP="dependencies/llama.cpp.zip"
    if [[ -f "$LLAMA_ZIP" ]]; then
        log_info "Extracting llama.cpp from $LLAMA_ZIP..."
        unzip -q -o "$LLAMA_ZIP"
    else
        log_warning "llama.cpp.zip not found, cloning from GitHub..."
        if [[ -d "llama.cpp" ]]; then
            rm -rf llama.cpp
        fi
        git clone https://github.com/ggerganov/llama.cpp.git || {
            log_error "Failed to clone llama.cpp"
            return 1
        }
    fi

    cd llama.cpp

    # 清理旧构建
    if [[ -d "build" ]]; then
        log_info "Cleaning previous build..."
        rm -rf build
    fi

    # 构建
    log_info "Configuring CMake..."
    mkdir -p build && cd build
    cmake .. -DCMAKE_BUILD_TYPE=Release || {
        log_error "CMake configuration failed"
        return 1
    }

    log_info "Building llama.cpp..."
    cmake --build . --config Release -j$(nproc) || {
        log_error "Build failed"
        return 1
    }

    if [[ -f "bin/llama-server" ]]; then
        log_success "llama-server built successfully"
    else
        log_warning "llama-server not found in expected location"
    fi

    cd "$PROJECT_ROOT"
    log_success "llama.cpp build completed"
}

# 安装前端依赖
install_frontend_deps() {
    log_step "Installing frontend dependencies..."

    cd "$PROJECT_ROOT/lpm_frontend"

    if [[ ! -f "package.json" ]]; then
        log_error "package.json not found in lpm_frontend/"
        return 1
    fi

    if [[ -d "node_modules" ]]; then
        log_info "node_modules exists, running npm install..."
        npm install || {
            log_error "npm install failed"
            return 1
        }
    else
        log_info "Running npm install..."
        npm install || {
            log_error "npm install failed"
            return 1
        }
    fi

    log_success "Frontend dependencies installed"
    cd "$PROJECT_ROOT"
}

# 配置 .env 文件
configure_env() {
    log_step "Configuring environment variables..."

    cd "$PROJECT_ROOT"

    if [[ ! -f ".env" ]]; then
        if [[ -f ".env.example" ]]; then
            log_info "Creating .env from .env.example..."
            cp .env.example .env
        else
            log_warning ".env file not found, creating default..."
            cat > .env << 'EOF'
# Application configurations
APP_ENV=dev
APP_VERSION=0.1.0
APP_PORT=8000
LOCAL_APP_PORT=8002
LOCAL_FRONTEND_PORT=3000
APP_WORD='hello world'

# Host Address
HOST_ADDRESS=http://127.0.0.1

# Complete URL settings
REGISTRY_SERVICE_URL=https://app.secondme.io
LOCAL_LLM_SERVICE_URL=http://127.0.0.1:8080/v1
REGISTRY_SHARE_SPACE_SERVICE_URL=https://app.secondme.io/api/space/share

# URL Transformation Configuration
LLM_SOURCE_PORT=5173
LLM_TARGET_PORT=8004
LLM_API_PREFIX=/api/chat

# Database configurations
DB_TYPE=sqlite
DB_FILE=data/sqlite/lpm.db
DB_POOL_SIZE=5
DB_POOL_RECYCLE=3600

# Flask configurations
FLASK_APP=lpm_kernel/app.py
FLASK_ENV=development

# Log configurations
LOG_DIR=logs
LOCAL_LOG_DIR=logs

# ChromaDB configurations
CHROMA_PERSIST_DIRECTORY=./data/chroma_db

# Base directory configurations
BASE_DIR=.
LOCAL_BASE_DIR=.

# Resource directories
RESOURCE_DIR=resources
RAW_CONTENT_DIR=${RESOURCE_DIR}/raw_content
DATA_PIPELINE_DIR=${RESOURCE_DIR}/L2/data_pipeline
USER_RAW_CONTENT_DIR=${RAW_CONTENT_DIR}
USER_DATA_PIPELINE_DIR=${DATA_PIPELINE_DIR}

# Application name
TEST_APP_NAME=lpm_kernel

TOKEN_ENCODING=cl100k_base
PREFER_LANGUAGE=en
DOCUMENT_CHUNK_SIZE=4000
DOCUMENT_CHUNK_OVERLAP=200
EMBEDDING_MAX_TEXT_LENGTH=3072
EOF
        fi
    else
        log_info ".env file already exists"
    fi

    log_success "Environment configured"
}

# 初始化数据库
init_database() {
    log_step "Initializing database..."

    cd "$PROJECT_ROOT"

    # 创建目录
    mkdir -p data/sqlite
    mkdir -p data/chroma_db
    mkdir -p logs
    mkdir -p run

    # 初始化 SQLite 数据库
    SQLITE_DB_PATH="data/sqlite/lpm.db"
    INIT_SQL="docker/sqlite/init.sql"

    if [[ ! -f "$SQLITE_DB_PATH" ]]; then
        if [[ -f "$INIT_SQL" ]]; then
            log_info "Creating database from init.sql..."
            sqlite3 "$SQLITE_DB_PATH" < "$INIT_SQL"
            log_success "Database created at $SQLITE_DB_PATH"
        else
            log_warning "init.sql not found, creating empty database..."
            sqlite3 "$SQLITE_DB_PATH" "SELECT 1;"
        fi
    else
        log_info "Database already exists"
    fi

    log_success "Database initialized"
}

# 初始化 ChromaDB
init_chromadb() {
    log_step "Initializing ChromaDB..."

    cd "$PROJECT_ROOT"

    # 设置环境变量
    export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"
    source .env 2>/dev/null || true

    # 初始化 ChromaDB
    if [[ -f "docker/app/init_chroma.py" ]]; then
        log_info "Running ChromaDB initialization..."
        poetry run python docker/app/init_chroma.py || {
            log_warning "ChromaDB initialization may have failed"
        }
    else
        log_warning "init_chroma.py not found"
    fi

    log_success "ChromaDB initialized"
}

# 运行数据库迁移
run_migrations() {
    log_step "Running database migrations..."

    cd "$PROJECT_ROOT"

    export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"
    source .env 2>/dev/null || true

    if [[ -f "scripts/run_migrations.py" ]]; then
        log_info "Running migrations..."
        poetry run python scripts/run_migrations.py || {
            log_warning "Migrations may have failed or nothing to migrate"
        }
    else
        log_warning "run_migrations.py not found"
    fi

    log_success "Migrations completed"
}

# 启动后端服务
start_backend() {
    log_step "Starting backend service..."

    cd "$PROJECT_ROOT"

    # 设置环境
    export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"
    source .env 2>/dev/null || true

    # 检查端口
    if lsof -i:8002 > /dev/null 2>&1; then
        log_warning "Port 8002 is already in use"
        read -p "Kill existing process? (y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            lsof -ti:8002 | xargs kill -9 2>/dev/null || true
        else
            log_info "Backend may already be running"
            return 0
        fi
    fi

    # 启动后端
    log_info "Starting Flask backend on port 8002..."
    nohup bash -c "poetry run python -m flask run --host=0.0.0.0 --port=8002" > logs/backend.log 2>&1 &
    echo $! > run/.backend.pid

    # 等待后端启动
    log_info "Waiting for backend to be ready..."
    for i in {1..60}; do
        if curl -s -f http://localhost:8002/health > /dev/null 2>&1; then
            log_success "Backend is ready at http://localhost:8002"
            return 0
        fi
        sleep 1
    done

    log_error "Backend failed to start within 60 seconds"
    log_info "Check logs/backend.log for details"
    return 1
}

# 启动前端服务
start_frontend() {
    log_step "Starting frontend service..."

    cd "$PROJECT_ROOT"

    FRONTEND_DIR="lpm_frontend"
    if [[ ! -d "$FRONTEND_DIR" ]]; then
        log_error "Frontend directory not found: $FRONTEND_DIR"
        return 1
    fi

    # 检查端口
    if lsof -i:3000 > /dev/null 2>&1; then
        log_warning "Port 3000 is already in use"
        read -p "Kill existing process? (y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            lsof -ti:3000 | xargs kill -9 2>/dev/null || true
        else
            log_info "Frontend may already be running"
            return 0
        fi
    fi

    cd "$FRONTEND_DIR"

    # 复制环境变量
    if [[ -f "../.env" ]]; then
        grep -E "^(HOST_ADDRESS|LOCAL_APP_PORT)=" ../.env > .env 2>/dev/null || true
    fi

    # 启动前端
    log_info "Starting Next.js frontend on port 3000..."
    nohup npm run dev > ../logs/frontend.log 2>&1 &
    echo $! > ../run/.frontend.pid

    # 等待前端启动
    log_info "Waiting for frontend to be ready..."
    for i in {1..120}; do
        if grep -q "Local:" ../logs/frontend.log 2>/dev/null || curl -s -f http://localhost:3000 > /dev/null 2>&1; then
            log_success "Frontend is ready at http://localhost:3000"
            cd "$PROJECT_ROOT"
            return 0
        fi
        sleep 1
    done

    log_warning "Frontend may still be starting..."
    cd "$PROJECT_ROOT"
    return 0
}

# 显示帮助
show_help() {
    echo "Usage: $0 [command]"
    echo
    echo "Commands:"
    echo "  all         Run full setup and start all services (default)"
    echo "  deps        Install system dependencies only"
    echo "  python      Install Python dependencies only"
    echo "  llama       Build llama.cpp only"
    echo "  frontend    Install frontend dependencies only"
    echo "  init        Initialize database and ChromaDB"
    echo "  start       Start services only"
    echo "  backend     Start backend only"
    echo "  frontend    Start frontend only"
    echo "  stop        Stop all services"
    echo "  restart     Restart all services"
    echo "  status      Show service status"
    echo "  help        Show this help message"
    echo
}

# 停止服务
stop_services() {
    log_step "Stopping services..."

    cd "$PROJECT_ROOT"

    # 停止后端
    if [[ -f "run/.backend.pid" ]]; then
        BPID=$(cat run/.backend.pid)
        if kill -0 $BPID 2>/dev/null; then
            kill $BPID
            log_info "Backend stopped (PID: $BPID)"
        fi
        rm run/.backend.pid
    fi

    # 停止前端
    if [[ -f "run/.frontend.pid" ]]; then
        FPID=$(cat run/.frontend.pid)
        if kill -0 $FPID 2>/dev/null; then
            kill $FPID
            log_info "Frontend stopped (PID: $FPID)"
        fi
        rm run/.frontend.pid
    fi

    # 强制杀死占用端口的进程
    lsof -ti:8002 | xargs kill -9 2>/dev/null || true
    lsof -ti:3000 | xargs kill -9 2>/dev/null || true

    log_success "All services stopped"
}

# 显示状态
show_status() {
    log_step "Checking service status..."

    cd "$PROJECT_ROOT"

    echo ""
    echo -e "${BOLD}Service Status:${RESET}"
    echo ""

    # 后端状态
    if [[ -f "run/.backend.pid" ]] && kill -0 $(cat run/.backend.pid) 2>/dev/null; then
        echo -e "  Backend:  ${GREEN}Running${RESET} (PID: $(cat run/.backend.pid))"
    else
        echo -e "  Backend:  ${RED}Stopped${RESET}"
    fi

    # 前端状态
    if [[ -f "run/.frontend.pid" ]] && kill -0 $(cat run/.frontend.pid) 2>/dev/null; then
        echo -e "  Frontend: ${GREEN}Running${RESET} (PID: $(cat run/.frontend.pid))"
    else
        echo -e "  Frontend: ${RED}Stopped${RESET}"
    fi

    # 端口检查
    echo ""
    echo -e "${BOLD}Port Status:${RESET}"
    if lsof -i:8002 > /dev/null 2>&1; then
        echo -e "  Port 8002 (Backend):  ${GREEN}In Use${RESET}"
    else
        echo -e "  Port 8002 (Backend):  ${RED}Available${RESET}"
    fi

    if lsof -i:3000 > /dev/null 2>&1; then
        echo -e "  Port 3000 (Frontend): ${GREEN}In Use${RESET}"
    else
        echo -e "  Port 3000 (Frontend): ${RED}Available${RESET}"
    fi

    echo ""
}

# 主函数
main() {
    COMMAND=${1:-all}

    case $COMMAND in
        all)
            show_header
            check_root
            check_system
            install_system_deps
            check_poetry
            check_python
            check_nodejs
            configure_env
            install_python_deps
            install_graphrag
            build_llama
            install_frontend_deps
            init_database
            init_chromadb
            run_migrations
            start_backend
            start_frontend

            echo ""
            log_success "=========================================="
            log_success "Second-Me setup completed!"
            log_success "=========================================="
            echo ""
            log_info "Services:"
            log_info "  Frontend: http://localhost:3000"
            log_info "  Backend:  http://localhost:8002"
            echo ""
            log_info "Logs:"
            log_info "  Backend:  logs/backend.log"
            log_info "  Frontend: logs/frontend.log"
            echo ""
            ;;
        deps)
            check_root
            check_system
            install_system_deps
            ;;
        python)
            check_poetry
            check_python
            install_python_deps
            install_graphrag
            ;;
        llama)
            build_llama
            ;;
        frontend)
            check_nodejs
            install_frontend_deps
            ;;
        init)
            configure_env
            init_database
            init_chromadb
            run_migrations
            ;;
        start)
            start_backend
            start_frontend
            ;;
        backend)
            start_backend
            ;;
        frontend)
            start_frontend
            ;;
        stop)
            stop_services
            ;;
        restart)
            stop_services
            sleep 2
            start_backend
            start_frontend
            ;;
        status)
            show_status
            ;;
        help|--help|-h)
            show_help
            ;;
        *)
            log_error "Unknown command: $COMMAND"
            show_help
            exit 1
            ;;
    esac
}

main "$@"
