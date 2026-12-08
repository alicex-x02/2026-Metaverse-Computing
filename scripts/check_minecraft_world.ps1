param([Parameter(Mandatory)][string]$Saves)
$ErrorActionPreference = 'Stop'
$locked = @()
foreach ($folder in (Get-ChildItem -LiteralPath $Saves -Directory)) {
    $path = Join-Path $folder.FullName 'session.lock'
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { continue }
    try {
        $handle = [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::None)
        $handle.Dispose()
    } catch [IO.IOException] {
        $code = $_.Exception.HResult -band 0xffff
        if ($code -notin @(32, 33)) { throw }
        $locked += $folder.Name
    }
}
ConvertTo-Json -InputObject @($locked) -Compress
