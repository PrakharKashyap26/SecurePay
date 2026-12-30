# SecurePay Live Demo Script (PowerShell)
# Assumes:
#   Terminal 1: FastAPI running on http://127.0.0.1:8000 with SECUREPAY_MODEL_DIR=ml\artifacts\synthetic_inr_20261229T165113Z
#   Terminal 2: Spring Boot running on http://127.0.0.1:8080 with demo profile & $env:SECUREPAY_ADMIN_KEY set
# Zero hardcoded secrets: requires $env:SECUREPAY_ADMIN_KEY to be set before running.

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($env:SECUREPAY_ADMIN_KEY)) {
    Write-Error "Set `$env:SECUREPAY_ADMIN_KEY in this shell before running DEMO_SCRIPT.ps1."
    exit 1
}

$mlBase  = "http://127.0.0.1:8000"
$apiBase = "http://127.0.0.1:8080"
$adminHeaders = @{ "X-Admin-Key" = $env:SECUREPAY_ADMIN_KEY }

Write-Host "`n=== 1. FastAPI Health & Model Metadata ===" -ForegroundColor Cyan
$health = Invoke-RestMethod -Method Get -Uri "$mlBase/v1/health"
$health | ConvertTo-Json -Depth 4
$model = Invoke-RestMethod -Method Get -Uri "$mlBase/v1/model"
$model | Select-Object model_version, selected_model, calibration_method, policy | ConvertTo-Json -Depth 4

Write-Host "`n=== 2. Direct ML Comparison: Same INR 15,000 Transfer ===" -ForegroundColor Cyan
$demos = Get-Content -Raw "ml\data\demo_payloads.json" | ConvertFrom-Json
$merchantPayload = ($demos | Where-Object { $_.name -eq "2_merchant_routine_15000_inr" }).payload | ConvertTo-Json -Depth 8
$studentPayload  = ($demos | Where-Object { $_.name -eq "3_student_anomalous_15000_inr" }).payload | ConvertTo-Json -Depth 8

$mScore = Invoke-RestMethod -Method Post -Uri "$mlBase/v1/score" -ContentType "application/json" -Body $merchantPayload
Write-Host "Merchant INR 15,000 -> risk_score=$($mScore.risk_score) band=$($mScore.risk_band) action=$($mScore.recommended_action) latency_ms=$($mScore.latency_ms)" -ForegroundColor Green
$mScore.reason_codes | ConvertTo-Json -Depth 4

$sScore = Invoke-RestMethod -Method Post -Uri "$mlBase/v1/score" -ContentType "application/json" -Body $studentPayload
Write-Host "Student  INR 15,000 -> risk_score=$($sScore.risk_score) band=$($sScore.risk_band) action=$($sScore.recommended_action) latency_ms=$($sScore.latency_ms)" -ForegroundColor Yellow
$sScore.reason_codes | ConvertTo-Json -Depth 4

Write-Host "`n=== 3. Backend Balances Before Transfers ===" -ForegroundColor Cyan
$before = Invoke-RestMethod -Method Get -Uri "$apiBase/api/demo/accounts"
$before | Format-Table reference, name, balance -AutoSize

Write-Host "`n=== 4. Routine Transfer (POST /api/demo/payments) ===" -ForegroundColor Cyan
$idemKey = "demo-replay-" + [guid]::NewGuid().ToString("N").Substring(0, 8)
$payBody = @{
    accountReference     = "SP100284"
    beneficiaryReference = "SP200381"
    amount               = 150.00
    deviceId             = "dev_SP100284"
    productCd            = "W"
} | ConvertTo-Json

$p1 = Invoke-RestMethod -Method Post -Uri "$apiBase/api/demo/payments" `
    -Headers @{ "Idempotency-Key" = $idemKey } `
    -ContentType "application/json" -Body $payBody
$p1 | ConvertTo-Json -Depth 4

$after1 = Invoke-RestMethod -Method Get -Uri "$apiBase/api/demo/accounts"
$after1 | Format-Table reference, name, balance -AutoSize

Write-Host "`n=== 5. Idempotency Replay & Mismatch Check ===" -ForegroundColor Cyan
$pReplay = Invoke-RestMethod -Method Post -Uri "$apiBase/api/demo/payments" `
    -Headers @{ "Idempotency-Key" = $idemKey } `
    -ContentType "application/json" -Body $payBody
Write-Host "Replay returned same ID: $($pReplay.id -eq $p1.id) (id=$($pReplay.id))" -ForegroundColor Green

$mismatchBody = @{
    accountReference     = "SP100284"
    beneficiaryReference = "SP200572"
    amount               = 999.00
    deviceId             = "dev_SP100284"
    productCd            = "W"
} | ConvertTo-Json

try {
    $mmResp = Invoke-WebRequest -Method Post -Uri "$apiBase/api/demo/payments" `
        -Headers @{ "Idempotency-Key" = $idemKey } `
        -ContentType "application/json" -Body $mismatchBody
    Write-Host "Mismatch check unexpectedly returned HTTP $($mmResp.StatusCode)" -ForegroundColor Red
} catch {
    $code = $_.Exception.Response.StatusCode.value__
    Write-Host "Mismatch rejected with HTTP $code" -ForegroundColor Green
}

Write-Host "`n=== 6. Anomalous High-Amount / Odd-Channel Transfer (Policy-Band Settlement) ===" -ForegroundColor Cyan
$balBeforeAnom = (Invoke-RestMethod -Method Get -Uri "$apiBase/api/demo/accounts" | Where-Object { $_.reference -eq "SP100284" }).balance
$anomKey = "demo-anom-" + [guid]::NewGuid().ToString("N").Substring(0, 8)
$anomBody = @{
    accountReference     = "SP100284"
    beneficiaryReference = "SP200572"
    amount               = 15000.00
    deviceId             = "dev_unknown_laptop"
    productCd            = "C"
} | ConvertTo-Json

$pAnom = Invoke-RestMethod -Method Post -Uri "$apiBase/api/demo/payments" `
    -Headers @{ "Idempotency-Key" = $anomKey } `
    -ContentType "application/json" -Body $anomBody
$pAnom | ConvertTo-Json -Depth 4
$balAfterAnom = (Invoke-RestMethod -Method Get -Uri "$apiBase/api/demo/accounts" | Where-Object { $_.reference -eq "SP100284" }).balance
Write-Host "SP100284 balance before=$balBeforeAnom after=$balAfterAnom (pending confirmation/OTP and rejected payments do not debit)" -ForegroundColor Yellow

Write-Host "`n=== 7. Admin Fraud Case Queue & Resolution ===" -ForegroundColor Cyan
$cases = Invoke-RestMethod -Method Get -Uri "$apiBase/api/admin/fraud-cases" -Headers $adminHeaders
$cases | Select-Object -First 5 id, paymentId, riskBand, recommendedAction, reviewStatus, modelVersion | Format-Table -AutoSize

$pending = $cases | Where-Object { $_.reviewStatus -eq "PENDING" } | Select-Object -First 1
if ($null -ne $pending) {
    # Rejected-band cases can be reviewed/rejected but never approved into settlement.
    $resolution = if ([double]$pending.riskScore -ge 0.80) { "REJECT" } else { "APPROVE" }
    Write-Host "Resolving pending case $($pending.id) with $resolution..." -ForegroundColor Cyan
    $resBody = @{
        resolution = $resolution
        note       = "Verified live during BCS586 presentation"
        reviewedBy = "demo-admin"
    } | ConvertTo-Json
    $resolved = Invoke-RestMethod -Method Patch -Uri "$apiBase/api/admin/fraud-cases/$($pending.id)" `
        -Headers $adminHeaders -ContentType "application/json" -Body $resBody
    $resolved | ConvertTo-Json -Depth 4
} else {
    Write-Host "No PENDING cases currently in queue. The demo profile normally seeds one rejected-band review example." -ForegroundColor Yellow
}

Write-Host "`n=== Demo Script Complete ===" -ForegroundColor Green
