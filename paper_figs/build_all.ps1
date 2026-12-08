param(
  [string]$Only = "",          # e.g. "-Only fig3" or "-Only algo2" ; empty = build everything
  [int]$Dpi = 600
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent          # repository root
$out  = Join-Path $root 'outputs\figures'
$env:PYTHONPATH = $root
New-Item -ItemType Directory -Force -Path $out | Out-Null

$figs = @(
  'q1\fig2_q1_style_matching.py',
  'q1\fig3_q1_shift_volcano.py',
  'q1\fig4_q1_shap_mediation.py',
  'q1\fig5_q1_counterfactual_recipe.py',
  'q2\fig6_q2_architecture.py',
  'q2\fig6b_q2_architecture_h.py',
  'q2\fig7_q2_pdr_ablation.py',
  'q2\fig8_q2_conformal_triage.py'
)

$algos = @(
  @{ src = 'pseudocode\algo1_q1_style_matching.tex';    name = 'algo1_q1_style_matching' },
  @{ src = 'pseudocode\algo2_q1_shap_mediation.tex';    name = 'algo2_q1_shap_mediation' },
  @{ src = 'pseudocode\algo3_q1_recipe_optimize.tex';   name = 'algo3_q1_recipe_optimize' },
  @{ src = 'pseudocode\algo4_q2_conformal_triage.tex';  name = 'algo4_q2_conformal_triage' }
)

Write-Host "=== 1) data figures (matplotlib) ==="
foreach ($f in $figs) {
    if ($Only -and ($f -notmatch [regex]::Escape($Only))) { continue }
    Write-Host ("--- {0}" -f $f)
    & python -X utf8 (Join-Path $PSScriptRoot $f)
    if ($LASTEXITCODE -ne 0) { Write-Host ("FAILED: {0}" -f $f); exit 1 }
}

Write-Host "=== 2) algorithm blocks (algorithm2e / XeLaTeX) ==="
foreach ($a in $algos) {
    if ($Only -and ($a.name -notmatch [regex]::Escape($Only))) { continue }
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'build_algo.ps1') `
        -Src (Join-Path $PSScriptRoot $a.src) -OutDir $out -Name $a.name -Dpi $Dpi
    if ($LASTEXITCODE -ne 0) { Write-Host ("FAILED: {0}" -f $a.src); exit 1 }
}

Write-Host "=== 3) inventory ==="
Get-ChildItem $out -File | Sort-Object Name |
    Select-Object Name, @{n='KB';e={[math]::Round($_.Length/1KB,1)}} |
    Format-Table -AutoSize
