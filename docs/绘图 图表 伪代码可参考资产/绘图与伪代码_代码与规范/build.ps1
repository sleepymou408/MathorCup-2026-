param(
  [Parameter(Mandatory=$true)][string]$Src,      # .tex source file (may sit under Chinese paths / have a Chinese name)
  [Parameter(Mandatory=$true)][string]$OutDir,   # delivery directory
  [Parameter(Mandatory=$true)][string]$Name,     # delivery base name, no extension
  [int]$Dpi = 600
)

$ErrorActionPreference = 'Stop'
$Src  = (Resolve-Path $Src).Path
$sd   = Split-Path $Src -Parent
$base = [IO.Path]::GetFileNameWithoutExtension($Src)

# =====================================================================
# xelatex / pdftocairo / pdftoppm cannot open paths or file names that
# contain non-ASCII characters. The whole project (including folders and
# .tex names) is Chinese, so every build runs inside a throw-away ASCII
# sandbox under %TEMP%:
#
#   %TEMP%\mmbuild_<pid>\mmstyle.tex ...   <- shared styles (parent dir)
#   %TEMP%\mmbuild_<pid>\src\__mmbuild__.tex  <- the figure / algorithm
#
# The source keeps `\input{../mmstyle.tex}`, which resolves to the
# sandbox root, exactly like in the original project layout.
# =====================================================================

$sandbox = $null
$candidates = @(
    ("{0}\mmbuild_{1}" -f $env:SystemDrive, $PID),
    ("C:\Users\Public\mmbuild_{0}" -f $PID),
    ("C:\mmbuild_{0}" -f $PID),
    (Join-Path ([IO.Path]::GetTempPath()) ("mmbuild_" + $PID))
)
foreach ($c in $candidates) {
    # the sandbox path itself must be pure ASCII, otherwise poppler fails again
    if ($c -notmatch '^[\x20-\x7E]+$') { continue }
    try {
        New-Item -ItemType Directory -Force -Path (Join-Path $c 'src') -ErrorAction Stop | Out-Null
        $sandbox = $c
        break
    } catch { continue }
}
if (-not $sandbox) {
    Write-Host "ERROR: cannot create an ASCII-only temporary build directory."
    exit 1
}
$sbSrc = Join-Path $sandbox 'src'

try {
    if (Test-Path $sandbox) { Remove-Item $sandbox -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $sbSrc | Out-Null

    # shared styles live next to the source's parent directory (project root)
    $styleDir = Split-Path $sd -Parent
    Get-ChildItem $styleDir -Filter *.tex -File -ErrorAction SilentlyContinue |
        ForEach-Object { Copy-Item $_.FullName $sandbox -Force }

    # the target file becomes an ASCII-named copy
    $workTex  = Join-Path $sbSrc '__mmbuild__.tex'
    $content  = [IO.File]::ReadAllText($Src, [Text.Encoding]::UTF8)
    [IO.File]::WriteAllText($workTex, $content, (New-Object Text.UTF8Encoding($false)))

    # ---- 1) compile twice inside the sandbox ----
    Push-Location $sbSrc
    $ok = $false
    for ($i = 1; $i -le 2; $i++) {
        $log = & xelatex -interaction=nonstopmode -halt-on-error '__mmbuild__.tex' 2>&1
        $ok  = ($log -join "`n") -match 'Output written'
        if (-not $ok) { break }
    }
    if (-not $ok) {
        Write-Host "COMPILE FAILED: $base"
        $lg = Get-Content (Join-Path $sbSrc '__mmbuild__.log') -Encoding UTF8
        $lg | Select-String -Pattern '^! ' | Select-Object -First 6 | ForEach-Object { Write-Host $_.Line }
        Write-Host "--- log tail ---"
        $lg | Select-Object -Last 30 | ForEach-Object { Write-Host $_ }
        Pop-Location; exit 1
    }

    $pdf = Join-Path $sbSrc '__mmbuild__.pdf'
    $svg = Join-Path $sbSrc '__mmbuild__.svg'
    $png = Join-Path $sbSrc '__mmbuild__.png'
    & pdftocairo -svg $pdf $svg 2>&1 | Out-Null
    & pdftoppm -r $Dpi -png -singlefile $pdf (Join-Path $sbSrc '__mmbuild__') 2>&1 | Out-Null
    if (-not (Test-Path $png)) {
        $alt = Join-Path $sbSrc '__mmbuild__-1.png'
        if (Test-Path $alt) { Move-Item $alt $png -Force }
    }
    Pop-Location

    foreach ($f in @($pdf, $svg, $png)) {
        if (-not (Test-Path $f)) { Write-Host "MISSING ARTIFACT: $f"; exit 1 }
    }

    # ---- 2) deliver ----
    if (-not (Test-Path $OutDir)) { New-Item -ItemType Directory -Force -Path $OutDir | Out-Null }
    Copy-Item $pdf (Join-Path $OutDir "$Name.pdf") -Force
    Copy-Item $svg (Join-Path $OutDir "$Name.svg") -Force
    Copy-Item $png (Join-Path $OutDir "$Name.png") -Force

    # ---- 3) report ----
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
