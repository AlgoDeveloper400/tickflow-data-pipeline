<#
Downloads the two third-party dependencies into BCK_EG1_V.3.02/third_party/ (they are not committed):
  * DuckDB  v1.5.5 (libduckdb-windows-amd64.zip -> duckdb.h/.hpp/.dll/.lib)
  * nlohmann/json v3.12.0 single header
Run from anywhere:   powershell -ExecutionPolicy Bypass -File scripts/fetch_dependencies.ps1
#>
$ErrorActionPreference = "Stop"
$DuckDbVersion = "v1.5.5"
$Third = Join-Path $PSScriptRoot "..\third_party"
New-Item -ItemType Directory -Force -Path "$Third\duckdb", "$Third\nlohmann" | Out-Null

$zip = Join-Path $env:TEMP "libduckdb-windows-amd64.zip"
Invoke-WebRequest "https://github.com/duckdb/duckdb/releases/download/$DuckDbVersion/libduckdb-windows-amd64.zip" -OutFile $zip
Expand-Archive -Path $zip -DestinationPath "$Third\duckdb" -Force
Remove-Item $zip

Invoke-WebRequest "https://github.com/nlohmann/json/releases/download/v3.12.0/json.hpp" -OutFile "$Third\nlohmann\json.hpp"
Write-Host "Dependencies ready in $Third"
