param(
    [Parameter(Mandatory = $true)]
    [string]$TaskDirectory,

    [string]$ResponsesFile = "",

    [string]$Manifest = "",

    [int]$BatchSize = 3,

    [double]$MinConfidence = 0.72,

    [int]$MaxAttempts = 1,

    [int]$TimeoutSeconds = 480,

    [int]$Workers = 3
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path $PSScriptRoot -Parent
$taskRoot = (Resolve-Path -LiteralPath $TaskDirectory).Path
$tasks = Join-Path $taskRoot "tasks.jsonl"

if (-not (Test-Path -LiteralPath $tasks)) {
    throw "Missing tasks file: $tasks"
}

if ([string]::IsNullOrWhiteSpace($ResponsesFile)) {
    $responses = Join-Path $taskRoot "responses.single_pass.jsonl"
} else {
    if ([System.IO.Path]::IsPathRooted($ResponsesFile)) {
        $responses = [System.IO.Path]::GetFullPath($ResponsesFile)
    } else {
        $responses = [System.IO.Path]::GetFullPath((Join-Path (Get-Location).Path $ResponsesFile))
    }
}

if ([string]::IsNullOrWhiteSpace($Manifest)) {
        $manifestPath = Join-Path $projectRoot "data\real_interaction_clips\manifest.jsonl"
} else {
    $manifestPath = (Resolve-Path -LiteralPath $Manifest).Path
}

$outputRoot = Join-Path $taskRoot "single_pass_output"
New-Item -ItemType Directory -Path $outputRoot -Force | Out-Null

Write-Output "Single-pass generation: low reasoning, batch_size=$BatchSize, workers=$Workers"
python (Join-Path $PSScriptRoot "run_codex_microbatches.py") `
    --task-directory $taskRoot `
    --responses $responses `
    --batch-size $BatchSize `
    --reasoning-effort low `
    --max-attempts $MaxAttempts `
    --timeout-seconds $TimeoutSeconds `
    --workers $Workers
if ($LASTEXITCODE -ne 0) { throw "Single-pass generation failed" }

python (Join-Path $projectRoot "run.py") finalize-mental `
    --tasks $tasks `
    --responses $responses `
    --output-dir $outputRoot
if ($LASTEXITCODE -ne 0) { throw "Single-pass finalization failed" }

$run = Get-ChildItem -LiteralPath $outputRoot -Directory |
    Where-Object { $_.Name -like "codex_mental_*" } |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
if (-not $run) { throw "Finalized output directory was not created" }

$predictions = Join-Path $run.FullName "predictions.jsonl"
$reviewQueue = Join-Path $run.FullName "human_review_queue.jsonl"
$acceptedPredictions = Join-Path $run.FullName "auto_accepted_predictions.jsonl"
$readable = Join-Path $run.FullName "readable"

python (Join-Path $PSScriptRoot "select_mental_retries.py") `
    --predictions $predictions `
    --output $reviewQueue `
    --min-confidence $MinConfidence `
    --purpose review
if ($LASTEXITCODE -ne 0) { throw "Quality-gate selection failed" }

$reviewIds = @{}
Get-Content -LiteralPath $reviewQueue -Encoding UTF8 | Where-Object { $_.Trim() } | ForEach-Object {
    $reviewIds[($_ | ConvertFrom-Json).sample_id] = $true
}
$acceptedRows = Get-Content -LiteralPath $predictions -Encoding UTF8 | Where-Object { $_.Trim() } | Where-Object {
    $row = $_ | ConvertFrom-Json
    -not $reviewIds.ContainsKey([string]$row.sample_id)
}
if ($acceptedRows.Count -gt 0) {
    ($acceptedRows -join "`n") + "`n" | Set-Content -LiteralPath $acceptedPredictions -Encoding UTF8
} else {
    Set-Content -LiteralPath $acceptedPredictions -Value "" -Encoding UTF8
}

python (Join-Path $PSScriptRoot "export_readable_predictions.py") `
    --predictions $predictions `
    --manifest $manifestPath `
    --output-dir $readable
if ($LASTEXITCODE -ne 0) { throw "Readable export failed" }

$predictionRows = Get-Content -LiteralPath $predictions -Encoding UTF8 |
    Where-Object { $_.Trim() } |
    ForEach-Object { $_ | ConvertFrom-Json }
$successCount = @($predictionRows | Where-Object { $_.result.status -eq "success" }).Count
$eligibleCount = @($predictionRows | Where-Object { $_.result.training_eligible -eq $true }).Count
$reviewCount = @(Get-Content -LiteralPath $reviewQueue -Encoding UTF8 | Where-Object { $_.Trim() }).Count

Write-Output "Single-pass complete: success=$successCount/$($predictionRows.Count), quality_gate_pass=$eligibleCount/$($predictionRows.Count), human_review=$reviewCount"
Write-Output "Predictions: $predictions"
Write-Output "Auto-accepted predictions: $acceptedPredictions"
Write-Output "Human review queue: $reviewQueue"
Write-Output "Readable output: $readable"
