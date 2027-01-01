param(
    [string]$Container = "rag_pgvector",
    [string]$Database = "rag_db",
    [string]$User = "rag_user",
    [string]$OutDir = "backups"
)

$ErrorActionPreference = "Stop"
if (-not (Test-Path $OutDir)) { New-Item -ItemType Directory -Path $OutDir | Out-Null }
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$dumpName = "${Database}_${ts}.dump"
$remotePath = "/tmp/$dumpName"
$localPath = Join-Path $OutDir $dumpName

docker exec $Container pg_dump -U $User -d $Database -Fc -f $remotePath
if ($LASTEXITCODE -ne 0) { throw "pg_dump failed with exit code $LASTEXITCODE" }

docker exec $Container pg_restore --list $remotePath | Out-Null
if ($LASTEXITCODE -ne 0) {
    docker exec $Container rm -f $remotePath | Out-Null
    throw "pg_restore --list failed with exit code $LASTEXITCODE"
}

docker cp "${Container}:${remotePath}" $localPath
if ($LASTEXITCODE -ne 0) {
    docker exec $Container rm -f $remotePath | Out-Null
    throw "docker cp failed with exit code $LASTEXITCODE"
}

docker exec $Container rm -f $remotePath | Out-Null

if (-not (Test-Path $localPath) -or (Get-Item $localPath).Length -le 0) {
    throw "Host backup file missing or empty: $localPath"
}

$sizeBytes = (Get-Item $localPath).Length
Write-Host "Backup verified (non-empty, $sizeBytes bytes) and saved to: $localPath"
