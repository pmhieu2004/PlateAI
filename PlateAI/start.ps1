param([switch]$InitOnly, [switch]$Quiet)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
function New-RandomHex([int]$Count) {
    $bytes = New-Object byte[] $Count
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
    return ([BitConverter]::ToString($bytes)).Replace('-', '').ToLowerInvariant()
}
if (-not (Test-Path -LiteralPath '.env')) {
    $adminPassword = New-RandomHex 16
    $lines = @(
        'APP_PORT=8000',
        'ADMIN_USERNAME=admin',
        "ADMIN_PASSWORD=$adminPassword",
        "APP_SECRET=$(New-RandomHex 32)",
        "POSTGRES_PASSWORD=$(New-RandomHex 24)"
    )
    [IO.File]::WriteAllLines((Join-Path $PSScriptRoot '.env'), $lines, (New-Object Text.UTF8Encoding $false))
    if (-not $Quiet) {
        Write-Host 'Created local configuration in .env. Keep this file private.'
        Write-Host 'Username: admin'
        Write-Host "Password: $adminPassword"
    }
} elseif (-not $Quiet) {
    Write-Host 'Using existing .env. Your login details are stored in that file.'
}
if ($InitOnly) { exit 0 }
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw 'Install Docker Desktop, open it, then run this script again.'
}
docker info --format '{{.ServerVersion}}' | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Docker is not ready. Open Docker Desktop and wait until it is running.' }
docker compose up -d --build --wait --wait-timeout 180
if ($LASTEXITCODE -ne 0) { throw 'Startup failed. Check the messages above; .env and database volumes were preserved.' }
$portLine = Get-Content -LiteralPath '.env' | Where-Object { $_ -match '^APP_PORT=' } | Select-Object -First 1
$portValue = if ($portLine) { ($portLine -split '=', 2)[1] } else { '8000' }
Write-Host "PlateAI is ready: http://localhost:$portValue"
Write-Host 'Stop: docker compose stop'
