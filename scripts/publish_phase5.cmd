@echo off
setlocal
cd /d "%~dp0.."
if errorlevel 1 exit /b 1

set "phase5_branch="
for /f "delims=" %%B in ('git branch --show-current') do set "phase5_branch=%%B"
if not "%phase5_branch%"=="phase-5" (
    echo Stopped: this script must run on phase-5.
    exit /b 1
)

git diff --cached --quiet
if errorlevel 1 (
    echo Stopped: existing staged changes need review before publishing.
    exit /b 1
)

rem Explicit files only: no .env, datasets, caches, results or terminal artifacts.
git add -- .gitignore README.md .dockerignore .dvc/.gitignore .dvc/config .dvcignore .env.example .github/workflows/ci.yml Dockerfile.api Dockerfile.ui Dockerfile.mlflow docker-compose.yml docs/phase5-dvc.md docs/phase5-mlops.md docs/phase5-discussion.md dvc.lock dvc.yaml params.yaml requirements-dvc.txt requirements-eval.txt requirements-mlflow.txt requirements-ui.txt src/ingestion/dvc_pipeline.py tests/test_dvc_lifecycle.py tests/test_dvc_pipeline.py tests/test_eval_pacing.py tests/test_evaluation.py eval/__init__.py eval/check_dependencies.py eval/golden_dataset.json eval/groq_client.py eval/run_eval.py scripts/publish_phase5.cmd
if errorlevel 1 exit /b 1

git diff --cached --check
if errorlevel 1 exit /b 1

git diff --cached --quiet
if errorlevel 1 (
    git -c user.name="alykabbani5" -c user.email="alykabbani5@gmail.com" commit -m "Implement Phase 5 MLOps lifecycle"
    if errorlevel 1 exit /b 1
)

git push origin HEAD:refs/heads/phase-5
if errorlevel 1 exit /b 1

echo Phase 5 published. Check GitHub Actions for Phase 5 validation.
git log -1 --format="%%h %%an (%%ae) %%s"
