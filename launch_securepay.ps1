# SecurePay One-Click Launcher (Windows PowerShell)
# Starts:
#   1) FastAPI Fraud Scoring Service on http://127.0.0.1:8000 (INR demo model)
#   2) Spring Boot Backend (H2 demo profile) on http://127.0.0.1:8080
# Waits until both respond healthy, then opens http://127.0.0.1:8080/ in your default browser.

$ErrorActionPreference = "Stop"
$RepoRoot = $PSScriptRoot
$BackendDir = Join-Path $RepoRoot "backend"
$ModelDir = "ml\artifacts\synthetic_inr_20261229T165113Z"

# Read admin key from environment or prompt interactively (never hardcoded)
$AdminKey = $env:SECUREPAY_ADMIN_KEY
if ([string]::IsNullOrWhiteSpace($AdminKey)) {
    $SecureInput = Read-Host -Prompt "Enter SECUREPAY_ADMIN_KEY for this demo session" -AsSecureString
    $Bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($SecureInput)
    try {
        $AdminKey = [Runtime.InteropServices.Marshal]::PtrToStringAuto($Bstr)
    } finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($Bstr)
    }
    if ([string]::IsNullOrWhiteSpace($AdminKey)) {
        Write-Error "SECUREPAY_ADMIN_KEY cannot be empty."
        exit 1
    }
}

Write-Host "Starting FastAPI ML service on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$mlCmd = "Set-Location '$RepoRoot'; `$env:SECUREPAY_MODEL_DIR='$ModelDir'; py -3.15 -m uvicorn ml.service.app:app --host 127.0.0.1 --port 8000"
Start-Process powershell -ArgumentList "-NoExit", "-Command", $mlCmd | Out-Null

Write-Host "Starting Spring Boot backend (demo profile) on http://127.0.0.1:8080 ..." -ForegroundColor Cyan
$AdminKeyEsc = $AdminKey.Replace("'", "''")
$beCmd = "Set-Location '$BackendDir'; `$env:FRAUD_SERVICE_URL='http://127.0.0.1:8000'; `$env:SECUREPAY_ADMIN_KEY='$AdminKeyEsc'; .\mvnw.cmd spring-boot:run '-Dspring-boot.run.profiles=demo'"
Start-Process powershell -ArgumentList "-NoExit", "-Command", $beCmd | Out-Null

function Wait-Endpoint([string]$Url, [string]$Label, [int]$TimeoutSec) {
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        try {
            $resp = Invoke-WebRequest -Uri $Url -TimeoutSec 2 -UseBasicParsing
            if ($resp.StatusCode -eq 200) {
                Write-Host "$Label is ready ($Url)." -ForegroundColor Green
                return $true
            }
        } catch {
            Start-Sleep -Seconds 1
        }
    }
    Write-Error "$Label did not become ready within ${TimeoutSec}s ($Url)."
    return $false
}

$mlReady = Wait-Endpoint "http://127.0.0.1:8000/v1/health" "FastAPI ML Service" 45
$beReady = Wait-Endpoint "http://127.0.0.1:8080/api/demo/accounts" "Spring Boot Backend" 90

if ($mlReady -and $beReady) {
    Write-Host "Opening SecurePay Demo Console at http://127.0.0.1:8080/ ..." -ForegroundColor Green
    Start-Process "http://127.0.0.1:8080/"
}
