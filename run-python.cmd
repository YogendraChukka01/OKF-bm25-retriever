@echo off
setlocal EnableExtensions DisableDelayedExpansion
if not defined TINY_RAG_PYTHON call :find_python
if not defined TINY_RAG_PYTHON (
    echo Python was not found. Set TINY_RAG_PYTHON to the path of Python 3.10 or later. 1>&2
    exit /b 1
)
if not exist "%TINY_RAG_PYTHON%" (
    echo TINY_RAG_PYTHON does not point to an existing executable. 1>&2
    exit /b 1
)
for %%I in ("%TINY_RAG_PYTHON%") do set "TINY_RAG_PYTHON=%%~fI"
if not "%TINY_RAG_PYTHON:\OpenAI.CodexPrimaryRuntime=%"=="%TINY_RAG_PYTHON%" (
    set "PYTHONPATH=%~dp0.tiny-rag-deps"
)
set "PYTHONDONTWRITEBYTECODE=1"
pushd "%~dp0" || exit /b 1
"%TINY_RAG_PYTHON%" %*
set "TINY_RAG_EXIT_CODE=%ERRORLEVEL%"
popd
exit /b %TINY_RAG_EXIT_CODE%

:find_python
set "TINY_RAG_LOOKUP=$registry = 'HKCU:\Software\Classes\Local Settings\Software\Microsoft\Windows\CurrentVersion\AppModel\Repository\Packages';"
set "TINY_RAG_LOOKUP=%TINY_RAG_LOOKUP% $packages = Get-ChildItem -LiteralPath $registry -ErrorAction SilentlyContinue | Where-Object PSChildName -like 'OpenAI.CodexPrimaryRuntime*' | Sort-Object { [version]($_.PSChildName.Split('_')[1]) } -Descending;"
set "TINY_RAG_LOOKUP=%TINY_RAG_LOOKUP% foreach ($package in $packages) { $candidate = Join-Path ($package.GetValue('PackageRootFolder')) 'dependencies\python\python.exe'; if (Test-Path -LiteralPath $candidate -PathType Leaf) { $candidate; exit } };"
set "TINY_RAG_LOOKUP=%TINY_RAG_LOOKUP% Get-Command python.exe -All -ErrorAction SilentlyContinue | Where-Object Source -notlike '*\Microsoft\WindowsApps\*' | Select-Object -First 1 -ExpandProperty Source"
for /f "delims=" %%I in ('powershell.exe -NoProfile -Command "%TINY_RAG_LOOKUP%"') do set "TINY_RAG_PYTHON=%%I"
exit /b
