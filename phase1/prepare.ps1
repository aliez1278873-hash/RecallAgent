# Windows x64. Download pinned, free public artifacts without accessing a model API.
$ErrorActionPreference = "Stop"
$localDir = Join-Path $PSScriptRoot "../.local"
New-Item -ItemType Directory -Force -Path $localDir | Out-Null

function Get-VerifiedArtifact([string]$Uri, [string]$Name, [string]$Digest) {
    $target = Join-Path $localDir $Name
    if (-not (Test-Path -LiteralPath $target)) {
        curl.exe --fail --location --retry 3 --continue-at - --output "$target.part" $Uri
        if ($LASTEXITCODE -ne 0) { throw "Download interrupted. Re-run to resume $Name." }
        if ((Get-FileHash -LiteralPath "$target.part").Hash -ne $Digest) {
            throw "Invalid SHA256. Inspect $target.part before retrying."
        }
        Rename-Item -LiteralPath "$target.part" -NewName $Name
    }
    if ((Get-FileHash -LiteralPath $target).Hash -ne $Digest) { throw "Invalid SHA256 for $Name." }
}

Get-VerifiedArtifact 'https://github.com/ggml-org/llama.cpp/releases/download/b13361/llama-b13361-bin-win-cpu-x64.zip' 'llama.zip' '1f5697de2e5a40aedc7ac3397603e1ff48babf8ee0e9fdabbb48155e68ba30dd'
Get-VerifiedArtifact 'https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/90862c4b9d2787eaed51d12237eafdfe7c5f6077/Qwen3-1.7B-Q8_0.gguf?download=true' 'qwen.gguf' '061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a'
$bin = Join-Path $localDir 'llama'
if (-not (Test-Path -LiteralPath (Join-Path $bin 'llama-server.exe'))) {
    Expand-Archive -LiteralPath (Join-Path $localDir 'llama.zip') -DestinationPath $bin
}
Write-Output "Ready for local inference."
