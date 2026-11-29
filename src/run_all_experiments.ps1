$ErrorActionPreference = "Continue"

$resultsRoot = "..\results"
$ckptRoot = "Checkpoint\KMeansExp"
$kList = @(1..15 | ForEach-Object { $_.ToString() })

# 1) Clean previous results and temporary checkpoints
if (Test-Path $resultsRoot) {
  Remove-Item -Path $resultsRoot -Recurse -Force
}
New-Item -ItemType Directory -Path $resultsRoot -Force | Out-Null

if (Test-Path $ckptRoot) {
  Remove-Item -Path $ckptRoot -Recurse -Force
}

$logFile = Join-Path $resultsRoot "batch_run.log"
Start-Transcript -Path $logFile -Force | Out-Null

$experiments = @(
  @{
    Name     = "noniid_10clients"
    Config   = "Configuration/scen2-nba-iot-10clients.json"
    DataPath = "../Data/N-BaIoT/noniid-10-Client_Data"
  },
  @{
    Name     = "iid_10clients"
    Config   = "Configuration/scen2-nba-iot-10clients.json"
    DataPath = $null
  },
  @{
    Name     = "iid_50clients"
    Config   = "Configuration/scen2-nba-iot-50clients.json"
    DataPath = $null
  },
  @{
    Name     = "noniid_50clients"
    Config   = "Configuration/scen2-nba-iot-50clients.json"
    DataPath = "../Data/N-BaIoT/nonIID-50-Client_Data"
  }
)

$totalSw = [System.Diagnostics.Stopwatch]::StartNew()
Write-Host "=== Batch Experiment Started: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
Write-Host "K list: $($kList -join ' ')"

try {
  foreach ($exp in $experiments) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    Write-Host "`n============================================================"
    Write-Host "[START] $($exp.Name) at $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    Write-Host "============================================================"

    $trainArgs = @(
      "run_kmeans_experiment.py",
      "--config", $exp.Config,
      "--num_runs", "5",
      "--exp_name", $exp.Name,
      "--save_latents",
      "--k_list"
    ) + $kList

    if ($exp.DataPath) {
      $trainArgs += @("--data_path", $exp.DataPath)
    }

    & python @trainArgs
    if ($LASTEXITCODE -ne 0) {
      Write-Warning "[WARN] Training exited with code $LASTEXITCODE for $($exp.Name). Moving to next step."
    }

    Write-Host "`n[PLOT] Running analyze_and_plot.py for $($exp.Name)..."
    & python analyze_and_plot.py --result_dir "../results/$($exp.Name)" --target_k 3
    if ($LASTEXITCODE -ne 0) {
      Write-Warning "[WARN] Plotting exited with code $LASTEXITCODE for $($exp.Name)."
    }

    $sw.Stop()
    Write-Host "[DONE] $($exp.Name) elapsed: $($sw.Elapsed.ToString('hh\:mm\:ss'))"
  }
}
finally {
  $totalSw.Stop()
  Write-Host "`n=== All Experiments Finished: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
  Write-Host "Total Elapsed: $($totalSw.Elapsed.ToString('hh\:mm\:ss'))"
  Stop-Transcript | Out-Null
}