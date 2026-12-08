<#
.SYNOPSIS
    Rebuild every example figure in 绘图方案_PaperFig (PDF + PNG + SVG).

.DESCRIPTION
    No arguments -> all 7 examples:
        powershell -ExecutionPolicy Bypass -File .\build_all.ps1
    Single example (substring match on file name):
        powershell -ExecutionPolicy Bypass -File .\build_all.ps1 -Only e3
    Higher bitmap resolution:
        powershell -ExecutionPolicy Bypass -File .\build_all.ps1 -Dpi 900

    Outputs land in .\out and are named after their script.
    Each script prints its own style self-check; [!!] marks a failed check.

.NOTES
    ASCII-only on purpose: Windows PowerShell 5.1 reads BOM-less scripts as ANSI,
    so a UTF-8 Chinese comment would break parsing. Keep this file pure ASCII.

    Requires: python (3.13) with matplotlib on PATH.
#>
param(
    [string]$Only = "",
    [int]$Dpi = 600
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = Split-Path -Parent $here

$env:PYTHONPATH = $repo
$env:PAPERFIG_DPI = "$Dpi"

$exampleDir = Join-Path $here "examples"
$files = @(Get-ChildItem -Path $exampleDir -Filter "e*.py" | Sort-Object Name)
if ($files.Count -eq 0) { throw "no e*.py under $exampleDir" }

$failed = @()
$started = Get-Date

foreach ($f in $files) {
    if ($Only -and ($f.Name -notlike "*$Only*")) { continue }
    Write-Host ("=== {0}" -f $f.Name) -ForegroundColor Cyan
    & python -X utf8 $f.FullName
    if ($LASTEXITCODE -ne 0) {
        $failed += $f.Name
        Write-Host ("  [FAIL] {0}" -f $f.Name) -ForegroundColor Red
    }
}

$elapsed = (Get-Date) - $started
Write-Host ""
Write-Host ("done in {0:N1} s" -f $elapsed.TotalSeconds) -ForegroundColor Green

$outDir = Join-Path $here "out"
Write-Host "outputs:" -ForegroundColor Green
Get-ChildItem -Path $outDir -File |
    Sort-Object Name |
    Format-Table @{ n = "file"; e = { $_.Name } },
                 @{ n = "KB"; e = { [math]::Round($_.Length / 1KB, 1) } },
                 @{ n = "time"; e = { $_.LastWriteTime.ToString("HH:mm:ss") } } -AutoSize

if ($failed.Count -gt 0) {
    Write-Host ("failed: {0}" -f ($failed -join ", ")) -ForegroundColor Red
    exit 1
}
