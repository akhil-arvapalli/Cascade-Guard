# CascadeGuard - Backend + Dashboard (PowerShell)
Set-Location $PSScriptRoot
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host " CascadeGuard - Backend + Dashboard" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Starting backend + dashboard on http://127.0.0.1:8000/dashboard" -ForegroundColor Green
Write-Host "(Ctrl+C to stop)" -ForegroundColor Green
Write-Host ""
python demo.py --serve
Read-Host "Press Enter to exit"
