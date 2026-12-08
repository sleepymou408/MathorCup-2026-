[CmdletBinding()] param([string]$Python, [switch]$FromRaw, [ValidateRange(1,3)][int]$Workers = 2)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
if (-not $Python) {
    $candidates = @(Join-Path $root '.venv/Scripts/python.exe')
    if ($env:VIRTUAL_ENV) { $candidates += (Join-Path $env:VIRTUAL_ENV 'Scripts/python.exe') }
    if (Get-Command git -ErrorAction SilentlyContinue) {
        $common = git -C $root rev-parse --path-format=absolute --git-common-dir 2>$null
        if ($LASTEXITCODE -eq 0 -and $common) { $candidates += (Join-Path (Split-Path $common -Parent) '.venv/Scripts/python.exe') }
    }
    $Python = $candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    if (-not $Python) { $Python = (Get-Command python -ErrorAction Stop).Source }
}
$env:PYTHONUTF8='1'
$callArgs = @((Join-Path $root 'reproduce_round4.py'), '--workers', "$Workers")
if ($FromRaw) { $callArgs += '--from-raw' }
& $Python @callArgs
exit $LASTEXITCODE
