param(
    [ValidateSet("Quick", "Full", "Test", "Demo", "Reports")]
    [string]$Mode = "Quick"
)

$ErrorActionPreference = "Continue"

Set-Location $PSScriptRoot

[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

function Invoke-Uv {
    param([string[]]$Arguments)

    Write-Host ""
    Write-Host ("[UV] " + ($Arguments -join " ")) -ForegroundColor Cyan

    & py -m uv @Arguments

    if ($LASTEXITCODE -ne 0) {
        throw ("Ошибка выполнения: " + ($Arguments -join " "))
    }
}

function Invoke-Module {
    param(
        [string]$Name,
        [string[]]$Options = @()
    )

    Invoke-Uv -Arguments (
        @("run", "--locked", "python", "-m", $Name) + $Options
    )
}

function Assert-File {
    param([string]$Path)

    if (-not (Test-Path $Path -PathType Leaf)) {
        throw "Отсутствует необходимый файл: $Path"
    }
}

function Invoke-Tests {
    param(
        [string]$Report = "reports/final/tests.xml"
    )

    $parent = Split-Path $Report -Parent

    New-Item -ItemType Directory -Force $parent | Out-Null

    Invoke-Module -Name "pytest" -Options @(
        "tests",
        "-q",
        "--junitxml=$Report"
    )
}

function Invoke-BaseExperiment {
    param([switch]$Quick)

    $options = @()

    if ($Quick) {
        $options = @("--quick")
    }

    Invoke-Module -Name "data.generate" -Options $options
    Invoke-Module -Name "src.features" -Options $options
    Invoke-Module -Name "src.train" -Options $options
    Invoke-Module -Name "src.evaluate" -Options $options
}

function Invoke-Reports {
    Assert-File "reports/evaluation/test_full.json"
    Assert-File "reports/benchmark/summary_full.csv"
    Assert-File "reports/rollout/summary.json"
    Assert-File "reports/monitoring/summary.json"
    Assert-File "reports/retraining/decision.json"

    Invoke-Module -Name "src.visualize"
    Invoke-Module -Name "src.visualize_benchmark"
    Invoke-Module -Name "src.visualize_rollout"
    Invoke-Module -Name "src.visualize_monitoring"
    Invoke-Module -Name "src.visualize_retraining"
}

function Assert-PortFree {
    param([int]$Port)

    $client = [Net.Sockets.TcpClient]::new()

    try {
        $client.Connect("127.0.0.1", $Port)
        $connected = $true
    }
    catch {
        $connected = $false
    }
    finally {
        $client.Dispose()
    }

    if ($connected) {
        throw "Порт $Port уже занят. Остановите предыдущий сервис."
    }
}

function Start-LocalApi {
    Assert-File "artifacts/generated/full/selected.joblib"
    Assert-PortFree -Port 8000

    $env:ORDERGEIST_CACHE_SIZE = "0"
    $env:ORDERGEIST_MONITORING = "1"

    $python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

    $process = Start-Process `
        -FilePath $python `
        -ArgumentList @(
            "-m", "uvicorn",
            "src.rollout_service:app",
            "--host", "127.0.0.1",
            "--port", "8000"
        ) `
        -WorkingDirectory $PSScriptRoot `
        -NoNewWindow `
        -PassThru

    $ready = $false

    try {
        for ($i = 0; $i -lt 120; $i++) {
            $process.Refresh()

            if ($process.HasExited) {
                throw "API завершился до готовности"
            }

            try {
                $response = Invoke-WebRequest `
                    -Uri "http://127.0.0.1:8000/ready" `
                    -UseBasicParsing `
                    -TimeoutSec 2 `
                    -ErrorAction Stop

                if ($response.StatusCode -eq 200) {
                    $ready = $true
                    break
                }
            }
            catch {
                Start-Sleep -Seconds 1
            }
        }

        if (-not $ready) {
            throw "API не подтвердил готовность"
        }
    }
    catch {
        if (-not $process.HasExited) {
            Stop-Process -Id $process.Id -Force
        }

        throw
    }

    return $process
}

function Stop-LocalApi {
    param($Process)

    if ($null -ne $Process) {
        $Process.Refresh()

        if (-not $Process.HasExited) {
            Stop-Process -Id $Process.Id -Force
        }
    }
}

$started = Get-Date

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host " ORDERGEIST | $Mode" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

Invoke-Uv -Arguments @(
    "sync",
    "--locked",
    "--python", "3.13"
)

switch ($Mode) {
    "Quick" {
        Invoke-BaseExperiment -Quick

        Invoke-Module -Name "pytest" -Options @(
            "tests/test_generate.py",
            "tests/test_features.py",
            "tests/test_training.py",
            "tests/test_evaluation.py",
            "-q"
        )
    }

    "Full" {
        Invoke-BaseExperiment

        Invoke-Module -Name "src.visualize"

        Invoke-Module -Name "src.benchmark" -Options @("--quick")
        Invoke-Module -Name "src.benchmark"

        Invoke-Module -Name "src.benchmark_quality"
        Invoke-Module -Name "src.benchmark_test_quality"
        Invoke-Module -Name "src.benchmark_report"
        Invoke-Module -Name "src.visualize_benchmark"

        Invoke-Module -Name "src.release_simulation"
        Invoke-Module -Name "src.visualize_rollout"

        Invoke-Module -Name "src.incident_simulation"
        Invoke-Module -Name "src.visualize_monitoring"

        $api = $null

        try {
            $api = Start-LocalApi
            Invoke-Module -Name "scripts.monitoring_smoke"
        }
        finally {
            Stop-LocalApi -Process $api
        }

        Invoke-Module -Name "data.extend"
        Invoke-Module -Name "src.retraining_data"
        Invoke-Module -Name "src.retrain"
        Invoke-Module -Name "src.evaluate_retraining"
        Invoke-Module -Name "scripts.verify_retraining_history"
        Invoke-Module -Name "src.benchmark_retraining"

        Invoke-Tests -Report "reports/retraining/tests.xml"

        Invoke-Module -Name "src.finalize_retraining"
        Invoke-Module -Name "src.visualize_retraining"

        Invoke-Tests
    }

    "Test" {
        Invoke-Tests
    }

    "Reports" {
        Invoke-Reports
    }

    "Demo" {
        Assert-PortFree -Port 8501

        $api = $null

        try {
            $api = Start-LocalApi

            Write-Host ""
            Write-Host "API: http://127.0.0.1:8000/docs"
            Write-Host "Дашборд: http://127.0.0.1:8501"

            Invoke-Uv -Arguments @(
                "run",
                "--locked",
                "streamlit",
                "run",
                "dashboard/app.py",
                "--server.address", "127.0.0.1",
                "--server.port", "8501"
            )
        }
        finally {
            Stop-LocalApi -Process $api
        }
    }
}

$elapsed = (Get-Date) - $started

Write-Host ""
Write-Host "Режим $Mode завершён." -ForegroundColor Green
Write-Host ("Продолжительность: " + $elapsed.ToString())