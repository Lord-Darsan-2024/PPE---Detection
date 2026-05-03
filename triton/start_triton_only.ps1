Set-StrictMode -Version Latest
Set-Location -Path $PSScriptRoot
docker-compose -f docker-compose.triton-only.yml up --build
