param(
    [ValidateSet('F2','F1','F5','ESC')][string]$Key = 'F2'
)
$ErrorActionPreference = 'Stop'
$current = Get-Process -Id $PID
$games = @(Get-Process java,javaw -ErrorAction SilentlyContinue | Where-Object {
    $_.SessionId -eq $current.SessionId -and $_.MainWindowTitle -match '^Minecraft\*? 1\.19\.2 - Singleplayer'
})
if ($games.Count -ne 1) { throw 'Expected one Minecraft 1.19.2 singleplayer client window.' }
$game = $games[0]
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class R2CWindow {
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr window);
    [DllImport("user32.dll")] public static extern void keybd_event(byte key, byte scan, uint flags, UIntPtr extra);
}
'@
$shell = New-Object -ComObject WScript.Shell
for ($attempt = 0; $attempt -lt 3 -and [R2CWindow]::GetForegroundWindow() -ne $game.MainWindowHandle; $attempt++) {
    [void]$shell.AppActivate($game.Id)
    [void][R2CWindow]::SetForegroundWindow($game.MainWindowHandle)
    Start-Sleep -Milliseconds 300
}
if ([R2CWindow]::GetForegroundWindow() -ne $game.MainWindowHandle) { throw 'Minecraft does not have input focus.' }
$keys = @{ F1 = 112; F2 = 113; F5 = 116; ESC = 27 }
[R2CWindow]::keybd_event($keys[$Key], 0, 0, [UIntPtr]::Zero)
Start-Sleep -Milliseconds 90
[R2CWindow]::keybd_event($keys[$Key], 0, 2, [UIntPtr]::Zero)
