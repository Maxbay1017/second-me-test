#!/bin/bash

# Import utility scripts
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/utils/logging.sh"
source "$SCRIPT_DIR/utils/os_detection.sh"
source "$SCRIPT_DIR/utils/install_config.sh"
source "$SCRIPT_DIR/utils/python_tools.sh"

# Use uv as the package manager (set to 1 to use uv, 0 to use poetry)
USE_UV=1

# Version
VERSION="1.0.0"

# Total number of stages
TOTAL_STAGES=6
CURRENT_STAGE=0
STAGE_NAME=""

# Trap ctrl-c and call cleanup
trap cleanup INT

# Cleanup function to restore terminal settings
cleanup() {
    echo -e "\n${YELLOW}Setup interrupted.${NC}"
    exit 1
}

# Display title and logo
display_header() {
    local title="$1"
    
    echo ""
    echo -e "${CYAN}"
    echo ' ███████╗███████╗ ██████╗ ██████╗ ███╗   ██╗██████╗       ███╗   ███╗███████╗'
    echo ' ██╔════╝██╔════╝██╔════╝██╔═══██╗████╗  ██║██╔══██╗      ████╗ ████║██╔════╝'
    echo ' ███████╗█████╗  ██║     ██║   ██║██╔██╗ ██║██║  ██║█████╗██╔████╔██║█████╗  '
    echo ' ╚════██║██╔══╝  ██║     ██║   ██║██║╚██╗██║██║  ██║╚════╝██║╚██╔╝██║██╔══╝  '
    echo ' ███████║███████╗╚██████╗╚██████╔╝██║ ╚████║██████╔╝      ██║ ╚═╝ ██║███████╗'
    echo ' ╚══════╝╚══════╝ ╚═════╝ ╚═════╝ ╚═╝  ╚═══╝╚═════╝       ╚═╝     ╚═╝╚══════╝'
    echo -e "${NC}"
    echo -e "${BOLD}Second-Me Setup Script v${VERSION}${NC}"
    echo -e "${GRAY}$(date)${NC}\n"
    
    if [ -n "$title" ]; then
        echo -e "${CYAN}====== $title ======${NC}"
        echo ""
    fi
}

# Display stage start
display_stage() {
    local stage_num=$1
    local stage_name=$2
    CURRENT_STAGE=$stage_num
    STAGE_NAME=$stage_name
    
    echo ""
    echo -e "${CYAN}====== Stage $stage_num/$TOTAL_STAGES: $stage_name ======${NC}"
    echo ""
}

# Setup and configure package managers (npm)
check_npm() {
    log_step "Checking npm installation..."
    
    # Check if npm is already installed
    if ! command -v npm &>/dev/null; then
        log_error "npm not found - please install npm manually"
        
        # Get system identification and show installation recommendations
        local system_id=$(get_system_id)
        get_npm_recommendation "$system_id"
        
        return 1
    fi

    log_success "npm check passed"
    return 0
}

# Check Node.js installation
check_node() {
    log_step "Checking Node.js installation..."
    
    local node_cmd=""
    
    # Check for node command
    if command -v node &>/dev/null; then
        node_cmd="node"
    # Also check for nodejs command as it's used on some Linux distributions
    elif command -v nodejs &>/dev/null; then
        node_cmd="nodejs"
    else
        log_error "Node.js is not installed, please install Node.js manually"
        
        # Get system identification and show installation recommendations
        local system_id=$(get_system_id)
        get_node_recommendation "$system_id"
        
        return 1
    fi
    
    # Check version (if needed)
    local version=$($node_cmd --version 2>&1 | sed 's/v//')
    log_success "Node.js check passed, using $node_cmd version $version"
    return 0
}

# Check if command exists
check_command() {
    if ! command -v $1 &> /dev/null; then
        return 1
    fi
    return 0
}

# Helper function to install dependencies
install_python_dependency() {
    # Check if pyproject.toml exists
    if [ ! -f "pyproject.toml" ]; then
        log_error "Missing pyproject.toml file"
        return 1
    fi

    # Install Python packages using uv into system Python (no venv)
    log_step "Installing Python packages using uv (system-wide)"

    # Check uv installation
    if ! check_uv; then
        if ! install_uv; then
            log_error "Failed to install uv"
            return 1
        fi
    fi

    # Install dependencies directly into the current Python environment
    log_info "Installing dependencies via uv (system-wide)..."

    # Try requirements.txt first (lpm_kernel/requirements.txt)
    if [ -f "lpm_kernel/requirements.txt" ]; then
        log_info "Installing from lpm_kernel/requirements.txt..."
        uv pip install --system -r lpm_kernel/requirements.txt || {
            log_warning "uv pip install failed, trying pip directly..."
            pip install -r lpm_kernel/requirements.txt || {
                log_error "Failed to install dependencies"
                return 1
            }
        }
    elif [ -f "requirements.txt" ]; then
        log_info "Installing from requirements.txt..."
        uv pip install --system -r requirements.txt || {
            pip install -r requirements.txt || {
                log_error "Failed to install dependencies"
                return 1
            }
        }
    else
        # Fall back to poetry/pip install from pyproject.toml
        log_info "Installing from pyproject.toml..."
        uv pip install --system -e . || {
            pip install -e . || {
                log_error "Failed to install dependencies from pyproject.toml"
                return 1
            }
        }
    fi

    # Verify key packages are installed
    log_info "Verifying key packages..."
    local required_packages=("flask" "chromadb" "langchain")
    for pkg in "${required_packages[@]}"; do
        if ! python -c "import $pkg" 2>/dev/null; then
            log_error "Package '$pkg' is not installed correctly"
            return 1
        else
            log_info "Package '$pkg' is installed correctly"
        fi
    done

    log_success "Python dependencies installed successfully (system-wide)"
    return 0
}

install_graphrag() {
    log_step "Installing graphrag"

    # Check the current graphrag version
    log_step "Checking graphrag version"
    GRAPHRAG_VERSION=$(pip show graphrag 2>/dev/null | grep "Version:" | cut -d " " -f2)
    GRAPHRAG_TARGET="1.2.1.dev27"
    GRAPHRAG_LOCAL_PATH="dependencies/graphrag-${GRAPHRAG_TARGET}.tar.gz"
    GRAPHRAG_MODIFIED="dependencies/graphrag-modified.tar.gz"

    if [ "$GRAPHRAG_VERSION" != "$GRAPHRAG_TARGET" ]; then
        log_info "Installing correct version of graphrag..."
        if [ -f "$GRAPHRAG_MODIFIED" ]; then
            log_info "Installing graphrag from modified tarball using uv (system-wide)..."
            # Install graphrag without dependencies first to avoid spacy model download failure
            uv pip install --system --no-deps --force-reinstall "$GRAPHRAG_MODIFIED" || {
                log_warning "Failed to install graphrag from modified tarball (non-fatal)"
            }
            # Then install deps separately, allow failure for spacy model
            uv pip install --system -r "$GRAPHRAG_MODIFIED" 2>/dev/null || {
                log_warning "Some graphrag dependencies failed to install (spacy model may need manual install)"
            }
        elif [ -f "$GRAPHRAG_LOCAL_PATH" ]; then
            log_info "Installing graphrag from local file using uv (system-wide)..."
            uv pip install --system --no-deps --force-reinstall "$GRAPHRAG_LOCAL_PATH" || {
                log_warning "Failed to install graphrag from local file (non-fatal)"
            }
            uv pip install --system -r "$GRAPHRAG_LOCAL_PATH" 2>/dev/null || {
                log_warning "Some graphrag dependencies failed to install (spacy model may need manual install)"
            }
        else
            log_warning "Local graphrag package not found, trying PyPI..."
            uv pip install --system graphrag || {
                log_warning "Failed to install graphrag from PyPI (non-fatal)"
            }
        fi
        log_success "Graphrag installation completed (spacy model may need manual install if failed)"
    else
        log_success "Graphrag version is correct, skipping installation"
    fi

    return 0
}

# Build llama.cpp
build_llama() {
    log_section "BUILDING LLAMA.CPP"
    
    LLAMA_LOCAL_ZIP="dependencies/llama.cpp.zip"
    
    # Check if llama.cpp directory exists
    if [ ! -d "llama.cpp" ]; then
        log_info "Setting up llama.cpp..."
        
        if [ -f "$LLAMA_LOCAL_ZIP" ]; then
            log_info "Using local llama.cpp archive..."
            if ! unzip -q "$LLAMA_LOCAL_ZIP"; then
                log_error "Failed to extract local llama.cpp archive"
                return 1
            fi
        else
            log_error "Local llama.cpp archive not found at: $LLAMA_LOCAL_ZIP"
            log_error "Please ensure the llama.cpp.zip file exists in the dependencies directory"
            return 1
        fi
    else
        log_info "Found existing llama.cpp directory"
    fi
    
    # Check if llama.cpp has been successfully compiled
    if [ -f "llama.cpp/build/bin/llama-server" ]; then
        log_info "Found existing llama-server build"
        # Check if executable file can be run and get version info
        if version_output=$(./llama.cpp/build/bin/llama-server --version 2>&1) && [[ $version_output == version:* ]]; then
            log_success "Existing llama-server build is working properly (${version_output}), skipping compilation"
            return 0
        else
            log_warning "Existing build seems broken or incompatible, will recompile..."
        fi
    fi
    
    # Enter llama.cpp directory and build
    cd llama.cpp
    
    # Clean previous build
    if [ -d "build" ]; then
        log_info "Cleaning previous build..."
        rm -rf build
    fi
    
    # Create and enter build directory
    log_info "Creating build directory..."
    mkdir -p build && cd build
    
    # Configure CMake
    log_info "Configuring CMake..."
    if ! cmake ..; then
        log_error "CMake configuration failed"
        cd ../..
        return 1
    fi
    
    # Build project
    log_info "Building project..."
    if ! cmake --build . --config Release; then
        log_error "Build failed"
        cd ../..
        return 1
    fi
    
    # Check build result
    if [ ! -f "bin/llama-server" ]; then
        log_error "Build failed: llama-server executable not found"
        log_error "Expected at: bin/llama-server"
        cd ../..
        return 1
    fi
    
    log_success "Found llama-server at: bin/llama-server"
    cd ../..
    log_section "LLAMA.CPP BUILD COMPLETE"
}

# Check and install pnpm if not present
check_pnpm() {
    log_step "Checking for pnpm installation"

    if ! command -v pnpm &>/dev/null; then
        log_warning "pnpm is not installed, will install it"
        return 1
    fi

    log_success "pnpm check passed: $(pnpm --version)"
    return 0
}

install_pnpm() {
    log_step "Installing pnpm..."

    if command -v pnpm &>/dev/null; then
        log_success "pnpm already installed"
        return 0
    fi

    # Set registry to mirror first to avoid SSL issues
    export COREPACK_INTEGRITY_KEYS=""
    export COREPACK_ENABLE_NETWORK=1

    # Install pnpm via npm (with SSL workaround) or corepack
    if command -v npm &>/dev/null; then
        # Disable strict SSL for corporate networks
        npm config set strict-ssl false
        npm config set registry https://registry.npmmirror.com

        npm install -g pnpm || {
            # Try corepack as fallback
            if command -v corepack &>/dev/null; then
                log_info "Trying corepack to install pnpm..."
                # Set mirror for corepack
                export PNPM_HOME="$HOME/.local/share/pnpm"
                export PATH="$PNPM_HOME:$PATH"
                corepack enable pnpm
                # Use npmmirror for pnpm downloads
                pnpm config set registry https://registry.npmmirror.com
            else
                log_error "Failed to install pnpm"
                return 1
            fi
        }
    elif command -v curl &>/dev/null; then
        # Install pnpm via curl with SSL skip
        log_info "Installing pnpm via curl..."
        curl -fsSL https://get.pnpm.io/install.sh | env PNPM_HOME="$HOME/.local/share/pnpm" sh - || {
            # Fallback: download and install manually
            log_warning "Trying alternative pnpm installation..."
            curl -fsSL http://npm.taobao.org/dist/pnpm -o /tmp/pnpm && \
                chmod +x /tmp/pnpm && \
                mv /tmp/pnpm "$HOME/.local/bin/pnpm" 2>/dev/null || \
                log_error "Failed to install pnpm"
        }
        export PNPM_HOME="$HOME/.local/share/pnpm"
        export PATH="$PNPM_HOME:$PATH"
    else
        log_error "Neither npm nor curl available to install pnpm"
        return 1
    fi

    # Set pnpm to use npmmirror
    if command -v pnpm &>/dev/null; then
        pnpm config set registry https://registry.npmmirror.com
        log_success "pnpm installed successfully"
    fi

    return 0
}

# Set up frontend environment
build_frontend() {
    log_section "SETTING UP FRONTEND"

    FRONTEND_DIR="lpm_frontend"

    # Enter frontend directory
    cd "$FRONTEND_DIR" || {
        log_error "Failed to enter frontend directory: $FRONTEND_DIR"
        log_error "Please ensure the directory exists and you have permission to access it."
        return 1
    }

    # Check and install pnpm if needed
    if ! check_pnpm; then
        if ! install_pnpm; then
            log_error "Failed to install pnpm"
            cd ..
            return 1
        fi
    fi

    # Set pnpm registry to China mirror for faster download
    log_info "Setting pnpm registry to npmmirror..."
    pnpm config set registry https://registry.npmmirror.com

    # Clean existing node_modules if exists (pnpm works better with clean state)
    if [ -d "node_modules" ]; then
        log_info "Removing existing node_modules for clean pnpm install..."
        rm -rf node_modules
    fi

    # Remove npm lock file if exists, pnpm uses pnpm-lock.yaml
    if [ -f "package-lock.json" ]; then
        log_info "Removing package-lock.json (pnpm uses pnpm-lock.yaml)..."
        rm -f package-lock.json
    fi

    # Install dependencies using pnpm
    log_info "Installing frontend dependencies using pnpm..."
    if ! pnpm install; then
        log_error "Failed to install frontend dependencies with pnpm"
        log_error "You can try running 'pnpm install' manually in the $FRONTEND_DIR directory"
        cd ..
        return 1
    fi

    # Verify that the installation was successful
    if [ ! -d "node_modules" ]; then
        log_error "node_modules directory not found after pnpm install"
        log_error "Frontend dependencies installation failed"
        cd ..
        return 1
    fi

    log_success "Frontend dependencies installed successfully with pnpm"
    cd ..
    log_section "FRONTEND SETUP COMPLETE"
}

# Show help information
show_help() {
    echo -e "${BOLD}Second-Me Setup Script v${VERSION}${NC}"
    echo -e "Usage: $0 [options] [command]"
    echo
    echo -e "Commands:"
    echo -e "  python\t\tSetup Python environment only"
    echo -e "  llama\t\t\tBuild llama.cpp only"
    echo -e "  frontend\t\tSetup frontend project only (uses pnpm)"
    echo -e "  (no command)\t\tPerform full installation"
    echo
    echo -e "Options:"
    echo -e "  --help\t\tShow this help information"
    echo -e "  --require-confirmation\tRequire confirmation when warnings are present"
    echo
    echo -e "Examples:"
    echo -e "  $0 \t\t\tPerform full installation"
    echo -e "  $0 python\t\tSetup Python environment only"
    echo -e "  $0 --require-confirmation\tRequire confirmation when warnings are present"
    echo
    echo -e "For a complete list of all available commands, run:"
    echo -e "  make help"
}

# Check system requirements
check_system_requirements() {
    log_step "Checking system requirements"
    
    # Detect system type
    local system_type=$(uname -s)
    log_info "Detected system type: $system_type"
    
    # Only check macOS version if on Mac
    if [[ "$system_type" == "Darwin" ]]; then
        local macos_version=$(sw_vers -productVersion)
        log_info "Detected macOS version: $macos_version"
        
        local major_version=$(echo "$macos_version" | cut -d. -f1)
        if [[ "$major_version" -lt 14 ]]; then
            log_error "This script requires macOS 14 (Sonoma) or later. Your version: $macos_version"
            return 1
        fi
    fi

    log_success "System requirements check passed"
    return 0
}

# Check required configuration files
check_config_files() {
    log_step "Checking necessary configuration files"
    
    # Check for .env file
    if [[ ! -f ".env" ]]; then
        log_error "Missing .env file"
        return 1
    fi
    
    log_success "All necessary configuration files are present"
    return 0
}

# Check directory permissions
check_directory_permissions() {
    log_step "Checking directory permissions"
    local errors=0
    local directories=("." "./scripts" "./run" "./logs")
    
    for dir in "${directories[@]}"; do
        if [[ ! -w "$dir" ]]; then
            log_error "Directory without write permission: $dir"
            errors=$((errors + 1))
        fi
    done
    
    if [[ $errors -eq 0 ]]; then
        log_success "Directory permissions check passed"
        return 0
    else
        return 1
    fi
}

# Check for potential conflicts
check_potential_conflicts() {
    log_info "Checking for potential conflicts"

    # System requirements check
    if ! check_system_requirements; then
        log_error "System requirements check failed"
        exit 1
    fi

    # Configuration files check
    if ! check_config_files; then
        log_error "Configuration files check failed"
        exit 1
    fi

    # Directory permissions check
    if ! check_directory_permissions; then
        log_error "Directory permissions check failed"
        exit 1
    fi

    if ! check_python; then
        log_error "python check failed, please install python first"
        exit 1
    fi

    if ! check_node; then
        log_error "Node.js check failed"
        exit 1
    fi

    if ! check_pnpm; then
        if ! install_pnpm; then
            log_error "pnpm installation failed"
            exit 1
        fi
    fi

    if ! check_cmake; then
        log_error "cmake check and installation failed"
        exit 1
    fi

    # Check for uv
    if ! check_uv; then
        if ! install_uv; then
            log_error "uv installation failed, please install uv manually"
            log_info "Install uv with: pip install uv  OR  curl -LsSf https://astral.sh/uv/install.sh | sh"
            exit 1
        fi
    fi

    return 0
}

check_python() {
    log_step "Checking for python installation"
    
    # Get the appropriate Python command
    local python_cmd=$(get_python_command)
    
    if [ -z "$python_cmd" ]; then
        log_error "python is not installed, please install python manually"
        
        # Get system identification and show installation recommendations
        local system_id=$(get_system_id)
        get_python_recommendation "$system_id"
        
        return 1
    fi
    
    # version > 3.12
    local version=$($python_cmd --version 2>&1 | cut -d ' ' -f 2)
    if [[ "$version" < "3.12" ]]; then
        log_error "python version $version is not supported, please install python 3.12 or higher"
        return 1
    fi
    
    log_success "python check passed, using $python_cmd version $version"
    return 0
}

check_uv() {
    log_step "Checking for uv installation"

    if ! command -v uv &>/dev/null; then
        log_warning "uv is not installed, will install it"
        return 1
    fi

    log_success "uv check passed: $(uv --version)"
    return 0
}

install_uv() {
    log_step "Installing uv..."

    if command -v uv &>/dev/null; then
        log_success "uv already installed"
        return 0
    fi

    # Install uv via pip or curl
    if command -v pip &>/dev/null; then
        pip install uv || {
            log_error "Failed to install uv via pip"
            return 1
        }
    elif command -v curl &>/dev/null; then
        curl -LsSf https://astral.sh/uv/install.sh | sh || {
            log_error "Failed to install uv via curl"
            return 1
        }
        # Add uv to PATH
        export PATH="$HOME/.local/bin:$PATH"
    else
        log_error "Neither pip nor curl available to install uv"
        return 1
    fi

    log_success "uv installed successfully"
    return 0
}

# Check and install cmake if not present
check_cmake() {
    log_step "Checking for cmake installation"
    
    if ! command -v cmake &>/dev/null; then
        log_warning "cmake is not installed, please install cmake manually"
        
        # Get system identification and show installation recommendations
        local system_id=$(get_system_id)
        get_cmake_recommendation "$system_id"
        
        return 1
    fi
    
    log_success "cmake check passed"
    return 0
}

# Check if SQLite is installed and available
check_sqlite() {
    log_step "Checking SQLite"
    
    if ! check_command "sqlite3"; then
        log_warning "SQLite3 is not installed or not in your PATH"
        
        log_error "Please install SQLite before continuing, database operations require this dependency"

        # Get system identification and show installation recommendations
        local system_id=$(get_system_id)
        get_sqlite_recommendation "$system_id"
        
        return 1
    fi
    
    # SQLite is installed
    local version=$(sqlite3 --version | awk '{print $1}')
    log_success "SQLite check passed, version $version"
    return 0
}

# Parse command line arguments
parse_args() {
    REQUIRE_CONFIRMATION=false
    
    while [[ $# -gt 0 ]]; do
        case $1 in
            --require-confirmation)
                REQUIRE_CONFIRMATION=true
                shift
                ;;
            python|llama|frontend)
                COMPONENT="$1"
                shift
                ;;
            *)
                log_error "Unknown argument: $1"
                show_help
                exit 1
                ;;
        esac
    done
}


# Main function
main() {
    # Display welcome message
    display_header "Second-Me Complete Installation"
    
    # Parse command line arguments
    parse_args "$@"
    
    # All pre-installation checks
    log_section "Running pre-installation checks"
    
    # 1. Basic tools check (most fundamental)
    if ! check_potential_conflicts; then
        log_error "Basic tools check failed"
        exit 1
    fi
    
    # Check SQLite installation
    if ! check_sqlite; then
        log_error "SQLite check failed"
        exit 1
    fi
    
    # Start installation process
    log_section "Starting installation"
    
    if ! install_python_dependency; then
        log_error "Failed to install python dependencies"
        exit 1
    fi

    if ! install_graphrag; then
        log_error "Failed to install graphrag"
        exit 1
    fi

    # 3. Build llama.cpp
    if ! build_llama; then
        exit 1
    fi
    
    # 4. Build frontend
    if ! build_frontend; then
        exit 1
    fi

    log_success "Installation complete!"
    return 0
}

# Start execution
main "$@"
