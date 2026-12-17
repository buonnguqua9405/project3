param(
    [ValidateRange(1, 100000)]
    [int] $Epochs = 3,
    [switch] $Resume
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    $python = '.\.venv\Scripts\python.exe'
    $out = 'runs/conus_high_load'
    $source = 'runs/experiment_09/best.pt'
    $options = @(
        '--train-dir', 'data/conus_high_load/train',
        '--val-dir', 'data/conus_high_load/val',
        '--epochs', $Epochs, '--warmup-epochs', '0',
        '--seed', '42', '--device', 'cpu',
        '--checkpoint', "$out/last.pt",
        '--best-checkpoint', "$out/best.pt",
        '--log-dir', "$out/tensorboard",
        '--csv', "$out/training_log.csv",
        '--save-replay-buffer'
    )
    if ($Resume) {
        if (-not (Test-Path -LiteralPath "$out/last.pt" -PathType Leaf)) {
            throw "Missing $out/last.pt"
        }
        $options += '--resume-train'
    } else {
        if ((Test-Path -LiteralPath "$out/last.pt") -or (Test-Path -LiteralPath "$out/best.pt")) {
            throw "A checkpoint already exists in $out. Use -Resume to continue."
        }
        $options += @('--finetune-from', $source)
    }
    & $python -B -m scripts.build_high_load --verify
    if ($LASTEXITCODE -ne 0) { throw 'Dataset verification failed.' }
    & $python -u train.py @options
    if ($LASTEXITCODE -ne 0) { throw 'Training failed.' }
} finally {
    Pop-Location
}
