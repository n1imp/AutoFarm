[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program $($Arguments -join ' ') falhou (EXIT=$LASTEXITCODE)."
    }
}

Push-Location (Join-Path $PSScriptRoot '..')
try {
    $root = (Get-Location).Path
    Invoke-Checked uv @('sync', '--locked', '--python', '3.11', '--group', 'release', '--no-build')
    $python = (Resolve-Path '.venv/Scripts/python.exe').Path
    Invoke-Checked $python @('-c', 'import sys, sysconfig, tkinter; assert sys.version_info[:2] == (3, 11) and sysconfig.get_platform() == ''win-amd64''; tkinter.Tcl()')
    $stage = (New-Item -ItemType Directory -Force -Path 'build/release-stage').FullName
    $run = (New-Item -ItemType Directory -Path (Join-Path $stage "run-$([guid]::NewGuid())")).FullName
    $testTemp = Join-Path $run 'tests'
    Invoke-Checked $python @('-m', 'pytest', '-m', 'not desktop', '--basetemp', $testTemp,
        '-o', "cache_dir=$stage/pytest-cache")
    Invoke-Checked $python @('-m', 'ruff', 'check', 'autofarm', 'tests')
    Invoke-Checked $python @('-m', 'mypy', 'autofarm', 'tests')

    Invoke-Checked $python @(
        '-m', 'PyInstaller', '--name', 'AutoFarm', '--onedir', '--console',
        '--hide-console', 'hide-early', '--python-option', 'u',
        '--python-option', 'X utf8', '--noupx', '--noconfirm',
        '--specpath', 'build', '--workpath', 'build/pyinstaller', '--distpath', $run,
        '--paths', $root, '--add-data', "$root/assets/fishing:assets/fishing",
        '--add-data', "$root/references:references", '--add-data', "$root/examples:examples",
        '--add-data', "$root/manifest.json:.", 'autofarm/__main__.py'
    )

    $app = Join-Path $run 'AutoFarm'
    Copy-Item -LiteralPath 'README.md' -Destination $app
    $archive = Join-Path $run 'AutoFarm-Windows-x64.zip'
    Invoke-Checked $python @('-m', 'zipfile', '-c', $archive, $app)

    $exe = Join-Path $app 'AutoFarm.exe'
    $smoke = (New-Item -ItemType Directory -Path (Join-Path $run 'smoke')).FullName
    Push-Location $smoke
    try {
        Invoke-Checked $exe @('fishing', '--patterns',
            (Join-Path $app '_internal/examples/fishing_patterns.json'),
            'images', (Join-Path $app '_internal/references/ready.png'))
        $examples = Join-Path $app 'examples'
        if (-not (Test-Path -LiteralPath (Join-Path $examples 'fishing_foreground.json'))) {
            throw 'O executável não extraiu os exemplos ao lado do pacote.'
        }
        Invoke-Checked $exe @('fishing', '--patterns',
            (Join-Path $examples 'fishing_patterns.json'),
            'images', (Join-Path $app '_internal/references/ready.png'))
        Invoke-Checked $exe @('simulate', '--cycles', '1', '--seed', '1', '--telemetry', 'smoke.jsonl')
        '{"case_id":"smoke","expected_alert":true,"observed_alert":true}' |
            Set-Content -LiteralPath 'labeled.jsonl' -Encoding utf8
        Invoke-Checked $exe @('report', 'labeled.jsonl')
    }
    finally {
        Pop-Location
    }
    $dist = (New-Item -ItemType Directory -Force -Path 'dist').FullName
    Move-Item -LiteralPath $archive -Destination $dist -Force
    Write-Host "Pacote gerado em $(Join-Path $dist 'AutoFarm-Windows-x64.zip')"
}
finally {
    Pop-Location
}
