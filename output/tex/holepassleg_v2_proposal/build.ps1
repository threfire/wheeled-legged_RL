$ErrorActionPreference = "Stop"

$projectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $projectDir "../../.."))
$pdfDir = $projectDir
if ((Test-Path -LiteralPath (Join-Path $repoRoot ".git")) -and
    ($projectDir -eq (Join-Path $repoRoot "output\tex\holepassleg_v2_proposal"))) {
    $pdfDir = Join-Path $repoRoot "output/pdf"
}
$buildDir = Join-Path ([System.IO.Path]::GetTempPath()) ("holepassleg-proposal-" + [guid]::NewGuid())
$outputPdf = Join-Path $pdfDir "holepassleg_v2_proposal_revised.pdf"

New-Item -ItemType Directory -Force -Path $pdfDir | Out-Null
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null
Push-Location $projectDir
try {
    latexmk -xelatex -interaction=nonstopmode -halt-on-error "-outdir=$buildDir" main.tex
    if ($LASTEXITCODE -ne 0) {
        throw "XeLaTeX compilation failed with exit code $LASTEXITCODE"
    }

    Copy-Item -LiteralPath (Join-Path $buildDir "main.pdf") -Destination $outputPdf -Force
    latexmk -C "-outdir=$buildDir" main.tex
    if ($LASTEXITCODE -ne 0) {
        throw "latexmk cleanup failed with exit code $LASTEXITCODE"
    }
    Remove-Item -LiteralPath $buildDir -Force
}
finally {
    Pop-Location
}

Write-Output "Created $outputPdf"
