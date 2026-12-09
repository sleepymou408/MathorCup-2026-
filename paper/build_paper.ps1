param(
  [string]$OutPdf = "",
  [switch]$RenderPages
)

$ErrorActionPreference = 'Stop'
$PaperDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $PaperDir
if (-not $OutPdf) { $OutPdf = Join-Path $PaperDir 'MathorCup2026_TrackA_Semifinal_Paper.pdf' }

# Build inside ASCII-only temp directory because xelatex on Windows cannot open Chinese paths
$sandbox = $null
foreach ($c in @(("C:\Users\Public\mcpaper_{0}" -f $PID),
                 (Join-Path ([IO.Path]::GetTempPath()) ("mcpaper_" + $PID)))) {
    if ($c -notmatch '^[\x20-\x7E]+$') { continue }
    try {
        New-Item -ItemType Directory -Force -Path (Join-Path $c 'figures') -ErrorAction Stop | Out-Null
        $sandbox = $c; break
    } catch { continue }
}
if (-not $sandbox) { Write-Host "ERROR: cannot create ASCII sandbox"; exit 1 }

try {
    # Copy .tex sources
    Get-ChildItem $PaperDir -Filter *.tex -File | ForEach-Object {
        $txt = [IO.File]::ReadAllText($_.FullName, [Text.Encoding]::UTF8)
        [IO.File]::WriteAllText((Join-Path $sandbox $_.Name), $txt, (New-Object Text.UTF8Encoding($false)))
    }
    # Copy vector PDFs from outputs/figures, outputs/figures_tikz and outputs/q2 industrial stress chart
    $figDst = Join-Path $sandbox 'figures'
    Get-ChildItem (Join-Path $RepoRoot 'outputs\figures') -Filter *.pdf -File | ForEach-Object {
        Copy-Item $_.FullName $figDst -Force
    }
    $tikzDir = Join-Path $RepoRoot 'outputs\figures_tikz'
    if (Test-Path $tikzDir) {
        Get-ChildItem $tikzDir -Filter *.pdf -File | ForEach-Object {
            Copy-Item $_.FullName $figDst -Force
        }
    }
    $indPdf = Join-Path $RepoRoot 'outputs\q2\round2_industrial_stress.pdf'
    if (Test-Path $indPdf) { Copy-Item $indPdf $figDst -Force }

    Push-Location $sandbox
    for ($pass = 1; $pass -le 2; $pass++) {
        Write-Host "=== XeLaTeX pass $pass ==="
        $log = & xelatex -interaction=nonstopmode -halt-on-error main.tex 2>&1
        if ($LASTEXITCODE -ne 0) {
            Write-Host "COMPILE FAILED on pass $pass"
            Get-Content main.log -Encoding UTF8 | Select-String -Pattern '^! |Error:|Undefined' | Select-Object -First 20 | ForEach-Object { Write-Host $_.Line }
            Write-Host "--- tail ---"
            Get-Content main.log -Encoding UTF8 | Select-Object -Last 35 | ForEach-Object { Write-Host $_ }
            Pop-Location
            exit 1
        }
    }

    $pdf = Join-Path $sandbox 'main.pdf'
    if (-not (Test-Path $pdf)) { Write-Host "MISSING main.pdf"; Pop-Location; exit 1 }
    Copy-Item $pdf $OutPdf -Force

    # Report page count & warnings
    $info = & pdfinfo $pdf 2>&1
    $pages = ($info | Select-String '^Pages:').Line
    Write-Host ("SUCCESS: {0} ({1})" -f $OutPdf, $pages)
    $warns = Get-Content main.log -Encoding UTF8 | Select-String -Pattern 'Overfull|Reference .* undefined|Citation .* undefined'
    Write-Host ("LaTeX warnings count: {0}" -f ($warns | Measure-Object).Count)
    if ($warns) { $warns | Select-Object -First 15 | ForEach-Object { Write-Host ("  " + $_.Line) } }

    if ($RenderPages) {
        $pgDir = Join-Path $sandbox 'pages'
        New-Item -ItemType Directory -Force -Path $pgDir | Out-Null
        & pdftoppm -r 130 -png $pdf (Join-Path $pgDir 'page') 2>&1 | Out-Null
        $outPgDir = Join-Path $PaperDir '_preview_pages'
        if (Test-Path $outPgDir) { Remove-Item $outPgDir -Recurse -Force }
        Copy-Item $pgDir $outPgDir -Recurse -Force
        Write-Host ("Rendered preview PNGs to: {0}" -f $outPgDir)
    }
    Pop-Location
}
finally {
    Remove-Item $sandbox -Recurse -Force -ErrorAction SilentlyContinue
}
