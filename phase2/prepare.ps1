$ErrorActionPreference="Stop"
$root=Join-Path $PSScriptRoot "../.local/minilm"
New-Item -ItemType Directory -Force -Path $root | Out-Null
$base="https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/resolve/e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
foreach ($file in @("tokenizer.json","onnx/model_quint8_avx2.onnx")) {
    $out=Join-Path $root (Split-Path $file -Leaf)
    $hash=if ($file -eq "tokenizer.json") {"2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8"} else {"98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f"}
    if (!(Test-Path $out) -or (Get-FileHash $out).Hash -ne $hash) {
        curl.exe -fsSL --retry 2 --max-time 240 -C - "$base/${file}?download=true" -o "$out.part"
        if ($LASTEXITCODE -or (Get-FileHash "$out.part").Hash -ne $hash) { throw "Check download $file" }
        Move-Item -LiteralPath "$out.part" -Destination $out -Force
    }
    Get-FileHash $out
}
$dest=Join-Path $root "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"
if (!(Test-Path $dest)) {
    curl.exe -fsSL --retry 2 https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken -o "$dest.part"
    if ($LASTEXITCODE) { throw "Could not download tokenizer" }
    Move-Item -LiteralPath "$dest.part" -Destination $dest
}
if ((Get-FileHash $dest).Hash -ne "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7") {throw "Invalid tokenizer"}
