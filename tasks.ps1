param(
    [ValidateSet("setup", "test", "lint", "sample", "eval", "api", "web", "lab", "build")]
    [string]$Task = "test"
)

$ErrorActionPreference = "Stop"

switch ($Task) {
    "setup" {
        python -m venv .venv
        .\.venv\Scripts\python.exe -m pip install --upgrade pip
        .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
        Push-Location web
        npm install
        Pop-Location
    }
    "test" {
        python -m pytest --cov=src/faultline --cov-report=term-missing
    }
    "lint" {
        python -m ruff check src tests scripts lab
        python -m mypy src/faultline
    }
    "sample" {
        python scripts/download_data.py --suite RE2 --sample 15
    }
    "eval" {
        python scripts/run_eval.py --suite all --boot-iters 1000
    }
    "api" {
        python -m uvicorn faultline.api.app:app --host 127.0.0.1 --port 8000
    }
    "web" {
        Push-Location web
        npm run dev
        Pop-Location
    }
    "lab" {
        python lab/run_lab.py
    }
    "build" {
        Push-Location web
        npm run build
        Pop-Location
    }
}
