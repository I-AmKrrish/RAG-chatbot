# Start DocMind FastAPI backend (port 8000) and Next.js frontend (port 3000)
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting DocMind FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backend = Start-Process -FilePath "$root\.venv\Scripts\python.exe" `
    -ArgumentList "-m", "uvicorn", "api:app", "--reload", "--port", "8000" `
    -WorkingDirectory $root `
    -PassThru

try {
    Write-Host "Starting DocMind Next.js frontend on http://localhost:3000 ..." -ForegroundColor Green
    Push-Location "$root\frontend"
    npm run dev
} finally {
    Pop-Location
    if ($backend -and -not $backend.HasExited) {
        Write-Host "Stopping FastAPI backend..." -ForegroundColor Yellow
        Stop-Process -Id $backend.Id -Force
    }
}
