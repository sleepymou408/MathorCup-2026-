param(
  [Parameter(Mandatory=$true)][string]$Src,      # .tex source (may sit under a Chinese path)
  [string]$OutDir = "",                          # default: <repo>\outputs\figures
  [string]$Name   = "",                          # default: source basename
  [int]$Dpi = 600
)

$ErrorActionPreference = 'Stop'
$Src = (Resolve-Path $Src).Path
$sd  = Split-Path $Src -Parent
$base = [IO.Path]::GetFileNameWithoutExtension($Src)
if (-not $Name)   { $Name = $base }
if (-not $OutDir) { $OutDir = Join-Path (Split-Path (Split-Path $sd -Parent) -Parent) 'outputs\figures' }

# =====================================================================
# xelatex / pdftocairo / pdftoppm cannot open non-ASCII paths on this
# machine, and the whole repo lives under a Chinese path. Every build
# therefore runs inside a throw-away ASCII sandbox under %TEMP%:
#
#   %TEMP%\pfbuild_<pid>\mmstyle.tex ...        <- shared styles
#   %TEMP%\pfbuild_<pid>\src\__build__.tex      <- this algorithm block
#
# The source keeps `\input{../mmstyle.tex}`, which resolves to the
# sandbox root exactly like it does in the repository layout.
# =====================================================================
$sandbox = $null
foreach ($c in @(("{0}\pfbuild_{1}" -f $env:SystemDrive, $PID),
                 ("C:\Users\Public\pfbuild_{0}" -f $PID),
                 (Join-Path ([IO.Path]::GetTempPath()) ("pfbuild_" + $PID)))) {
    if ($c -notmatch '^[\x20-\x7E]+$') { continue }
    try {
        New-Item -ItemType Directory -Force -Path (Join-Path $c 'src') -ErrorAction Stop | Out-Null
        $sandbox = $c; break
    } catch { continue }
}
if (-not $sandbox) { Write-Host "ERROR: cannot create an ASCII-only build directory."; exit 1 }
$sbSrc = Join-Path $sandbox 'src'

try {
    if (Test-Path $sandbox) { Remove-Item $sandbox -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $sbSrc | Out-Null

    # shared styles live in the parent of the source directory (paper_figs\)
    $styleDir = Split-Path $sd -Parent
    Get-ChildItem $styleDir -Filter *.tex -File -ErrorAction SilentlyContinue |
        ForEach-Object { Copy-Item $_.FullName $sandbox -Force }

    $workTex = Join-Path $sbSrc '__build__.tex'
    $content = [IO.File]::ReadAllText($Src, [Text.Encoding]::UTF8)
    [IO.File]::WriteAllText($workTex, $content, (New-Object Text.UTF8Encoding($false)))

    Push-Location $sbSrc
    $ok = $false
    for ($i = 1; $i -le 2; $i++) {
        $log = & xelatex -interaction=nonstopmode -halt-on-error '__build__.tex' 2>&1
        $ok  = ($log -join "`n") -match 'Output written'
        if (-not $ok) { break }
    }
    if (-not $ok) {
        Write-Host "COMPILE FAILED: $base"
        $lg = Get-Content (Join-Path $sbSrc '__build__.log') -Encoding UTF8
        $lg | Select-String -Pattern '^! ' | Select-Object -First 8 | ForEach-Object { Write-Host $_.Line }
        Write-Host "--- log tail ---"
        $lg | Select-Object -Last 30 | ForEach-Object { Write-Host $_ }
        Pop-Location; exit 1
    }

    $pdf = Join-Path $sbSrc '__build__.pdf'
    $svg = Join-Path $sbSrc '__build__.svg'
    $png = Join-Path $sbSrc '__build__.png'
    & pdftocairo -svg $pdf $svg 2>&1 | Out-Null
    & pdftoppm -r $Dpi -png -singlefile $pdf (Join-Path $sbSrc '__build__') 2>&1 | Out-Null
    if (-not (Test-Path $png)) {
        $alt = Join-Path $sbSrc '__build__-1.png'
        if (Test-Path $alt) { Move-Item $alt $png -Force }
    }
    Pop-Location

    foreach ($f in @($pdf, $svg, $png)) {
        if (-not (Test-Path $f)) { Write-Host "MISSING ARTIFACT: $f"; exit 1 }
    }

    if (-not (Test-Path $OutDir)) { New-Item -ItemType Directory -Force -Path $OutDir | Out-Null }
    Copy-Item $pdf (Join-Path $OutDir "$Name.pdf") -Force
    Copy-Item $svg (Join-Path $OutDir "$Name.svg") -Force
    Copy-Item $png (Join-Path $OutDir "$Name.png") -Force

    Add-Type -AssemblyName System.Drawing
    $img = [System.Drawing.Image]::FromFile($png)
    $w = $img.Width; $h = $img.Height; $img.Dispose()
    $wcm = [math]::Round($w / $Dpi * 2.54, 2)
    $hcm = [math]::Round($h / $Dpi * 2.54, 2)
    Write-Host ("OK  {0}  png {1}x{2} px = {3} cm x {4} cm @ {5} dpi" -f $Name, $w, $h, $wcm, $hcm, $Dpi)
}
finally {
    Remove-Item $sandbox -Recurse -Force -ErrorAction SilentlyContinue
}
