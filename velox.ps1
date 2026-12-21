<#
.SYNOPSIS
    Zero-dependency Windows task runner for Velox (like `pnpm run <script>`).
.EXAMPLE
    .\velox.ps1 dev
    .\velox.ps1 build
    .\velox.ps1 check
    .\velox.ps1 dist
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("dev", "prod", "build", "lint", "test", "check", "dist", "help")]
    [string]$Task = "help"
)

$ErrorActionPreference = "Stop"

switch ($Task) {
    "dev"   { cargo run }
    "prod"  { cargo run --release }
    "build" { cargo build --release }
    "lint"  { cargo clippy --all-targets -- -D warnings }
    "test"  { cargo test }
    "check" {
        cargo clippy --all-targets -- -D warnings
        cargo test
    }
    "dist"  {
        cargo build --release
        $stage = "dist\velox-windows-x64"
        New-Item -ItemType Directory -Force -Path $stage | Out-Null
        Copy-Item "target\release\velox.exe" "$stage\" -Force
        if (Test-Path "target\release\DirectML.dll") {
            Copy-Item "target\release\DirectML.dll" "$stage\" -Force
        }
        Copy-Item "README.md", "LICENSE" "$stage\" -Force
        Compress-Archive -Path "$stage\*" -DestinationPath "dist\velox-windows-x64.zip" -Force
        Write-Host "Created dist\velox-windows-x64.zip" -ForegroundColor Green
    }
    default {
        Write-Host "Velox Task Runner" -ForegroundColor Cyan
        Write-Host "  .\velox.ps1 dev    - Run desktop app (debug)"
        Write-Host "  .\velox.ps1 prod   - Run desktop app (release)"
        Write-Host "  .\velox.ps1 build  - Build release executable"
        Write-Host "  .\velox.ps1 lint   - Run cargo clippy (-D warnings)"
        Write-Host "  .\velox.ps1 test   - Run unit tests"
        Write-Host "  .\velox.ps1 check  - Run clippy + tests"
        Write-Host "  .\velox.ps1 dist   - Build & package portable ZIP in dist/"
    }
}
