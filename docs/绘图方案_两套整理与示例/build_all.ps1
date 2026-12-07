# =====================================================================
#  build_all.ps1 -- rebuild every example in both schemes, zero arguments.
#
#  Usage:   .\build_all.ps1            (compile all .tex and .py examples)
#           .\build_all.ps1 -Only A1    (only stems containing "A1")
#
#  Why zero-argument: Windows PowerShell 5.1 mis-binds script parameters when
#  the VALUE contains CJK characters (AmbiguousParameterSet). This script
#  therefore discovers targets itself with Get-ChildItem and never receives a
#  CJK path on the command line.
#
#  This file is ASCII-only on purpose: PS 5.1 reads BOM-less .ps1 files with
#  the ANSI code page.
# =====================================================================
param([string]$Only = '', [int]$Dpi = 600, [switch]$Quiet)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

# Poppler (pdftocairo / pdftoppm) cannot open CJK paths, while the package folder
# name is CJK.  So all poppler work happens in a scratch folder at the drive root
# (ASCII), and the results are copied back with Copy-Item (.NET, CJK-safe).
$scratch = Join-Path ([IO.Path]::GetPathRoot($root)) '_dsh_fig_scratch'
New-Item -ItemType Directory -Force -Path $scratch | Out-Null

function Compile-One {
  param([string]$TexPath, [string]$OutDir, [int]$Dpi)
  # NOTE: PS 5.1 rejects "Split-Path -LiteralPath ... -Parent" (AmbiguousParameterSet),
  #       so use the .NET API instead of the cmdlet here.
  $dir  = [IO.Path]::GetDirectoryName($TexPath)
  $stem = [IO.Path]::GetFileNameWithoutExtension($TexPath)
  $log  = Join-Path $dir '__build.log'
  Push-Location -LiteralPath $dir
  try {
    for ($i = 1; $i -le 2; $i++) {
      & xelatex -interaction=nonstopmode -halt-on-error ($stem + '.tex') *> $log
      if ($LASTEXITCODE -ne 0) {
        Write-Host ('  FAIL  ' + $stem) -ForegroundColor Red
        Get-Content -LiteralPath $log |
          Select-String -Pattern '^!|^l\.[0-9]|Missing character' |
          Select-Object -First 20 | ForEach-Object { Write-Host ('        ' + $_) }
        return $false
      }
    }

    # --- rasterise / vectorise in the ASCII scratch folder ---
    Copy-Item -LiteralPath ($stem + '.pdf') (Join-Path $scratch ($stem + '.pdf')) -Force
    Push-Location -LiteralPath $scratch
    try {
      & pdftocairo -svg ($stem + '.pdf') ($stem + '.svg') 2>&1 | Out-Null
      & pdftoppm -r $Dpi -png -singlefile ($stem + '.pdf') $stem 2>&1 | Out-Null
      if (-not (Test-Path -LiteralPath (Join-Path $scratch ($stem + '.png')))) {
        Write-Host ('  FAIL  ' + $stem + '  (poppler produced no png)') -ForegroundColor Red
        return $false
      }
    }
    finally { Pop-Location }

    foreach ($ext in '.pdf', '.svg', '.png') {
      $s = Join-Path $scratch ($stem + $ext)
      if (Test-Path -LiteralPath $s) {
        Copy-Item -LiteralPath $s (Join-Path $OutDir ($stem + $ext)) -Force
        Remove-Item -LiteralPath $s -ErrorAction SilentlyContinue
      }
    }

    $png = Join-Path $OutDir ($stem + '.png')
    Add-Type -AssemblyName System.Drawing
    $img = [System.Drawing.Image]::FromFile($png)
    $w = [math]::Round($img.Width  / $Dpi * 2.54, 2)
    $h = [math]::Round($img.Height / $Dpi * 2.54, 2)
    $img.Dispose()
    Write-Host ('  OK    ' + $stem.PadRight(24) + $w + ' x ' + $h + ' cm') -ForegroundColor Green
    return $true
  }
  finally {
    # drop build by-products so examples/ keeps only .tex / .py
    # (pdf/png/svg were already copied into out/)
    foreach ($ext in '.aux', '.log', '.pdf') {
      Remove-Item -LiteralPath (Join-Path $dir ($stem + $ext)) -ErrorAction SilentlyContinue
    }
    Remove-Item -LiteralPath $log -ErrorAction SilentlyContinue
    Pop-Location
  }
}

$fail = 0; $done = 0
$schemes = Get-ChildItem -LiteralPath $root -Directory |
           Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'examples') } |
           Sort-Object Name

foreach ($s in $schemes) {
  $ex  = Join-Path $s.FullName 'examples'
  $out = Join-Path $s.FullName 'out'
  New-Item -ItemType Directory -Force -Path $out | Out-Null
  Write-Host ''
  Write-Host ('== ' + $s.Name) -ForegroundColor Cyan

  foreach ($f in (Get-ChildItem -LiteralPath $ex -Filter '*.tex' | Sort-Object Name)) {
    if ($Only -and ($f.BaseName -notlike ('*' + $Only + '*'))) { continue }
    if (Compile-One -TexPath $f.FullName -OutDir $out -Dpi $Dpi) { $done++ } else { $fail++ }
  }

  foreach ($f in (Get-ChildItem -LiteralPath $ex -Filter '*.py' | Sort-Object Name)) {
    if ($Only -and ($f.BaseName -notlike ('*' + $Only + '*'))) { continue }
    Push-Location -LiteralPath $ex
    try {
      # python 把警告写到 stderr；若沿用 ErrorActionPreference=Stop，PowerShell 会把
      # 它当成终止性错误并中断子进程。这里临时放开，只按退出码判断成败。
      $prev = $ErrorActionPreference
      $ErrorActionPreference = 'Continue'
      try {
        & python $f.Name 2>&1 | ForEach-Object { Write-Host ('        ' + $_) }
      }
      finally { $ErrorActionPreference = $prev }
      if ($LASTEXITCODE -ne 0) { Write-Host ('  FAIL  ' + $f.BaseName) -ForegroundColor Red; $fail++ }
      else { Write-Host ('  OK    ' + $f.BaseName + '  (matplotlib)') -ForegroundColor Green; $done++ }
    }
    finally { Pop-Location }
  }
}

Write-Host ''
Write-Host ('Done. ok=' + $done + '  fail=' + $fail) -ForegroundColor $(if ($fail -eq 0) { 'Green' } else { 'Red' })
if ($fail -gt 0) { exit 1 }
