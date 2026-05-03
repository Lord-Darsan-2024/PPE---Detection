Set-StrictMode -Version Latest
Set-Location -Path $PSScriptRoot
docker-compose --profile app up --build
