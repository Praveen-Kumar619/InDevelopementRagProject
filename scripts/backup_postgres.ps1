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
docker exec $Container pg_restore --list $remotePath | Out-Null
docker cp "${Container}:${remotePath}" $localPath
docker exec $Container rm -f $remotePath

Write-Host "Backup verified and saved to: $localPath"

