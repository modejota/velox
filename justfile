# Velox task runner (install `just` via `winget install Casey.Just` or use `.\velox.ps1`)

set windows-shell := ["pwsh.exe", "-NoLogo", "-Command"]

# List available tasks
default:
    @just --list

# Run the desktop app in debug mode
dev:
    cargo run

# Run the desktop app in optimized release mode
prod:
    cargo run --release

# Build optimized release binary
build:
    cargo build --release

# Run strict Clippy lints + unit tests
check:
    cargo clippy --all-targets -- -D warnings
    cargo test

# Package a portable Windows ZIP in dist/
dist: build
    New-Item -ItemType Directory -Force -Path dist/velox-windows-x64 | Out-Null
    Copy-Item target/release/velox.exe dist/velox-windows-x64/ -Force
    if (Test-Path target/release/DirectML.dll) { Copy-Item target/release/DirectML.dll dist/velox-windows-x64/ -Force }
    Copy-Item README.md, LICENSE dist/velox-windows-x64/ -Force
    Compress-Archive -Path dist/velox-windows-x64/* -DestinationPath dist/velox-windows-x64.zip -Force
    Write-Host "Packaged dist/velox-windows-x64.zip"
