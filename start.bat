@echo off
rem DepthWizard on Windows: creates .venv on first run, installs the package, then starts the server and opens
rem the browser. Pass a model name or checkpoint path to override the default, e.g.  start.bat v3a-small
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating Python virtual environment...
    python -m venv .venv || goto :error
)
call .venv\Scripts\activate.bat
if not exist ".venv\Scripts\depthwizard.exe" (
    echo Installing DepthWizard...
    python -m pip install -e . || goto :error
)
if not exist "depthwizard\static\index.html" echo Viewer not built yet: run "npm ci" then "npm run build" in web\ - needs Node 18 or newer.
set WEIGHTS=%~1
if "%WEIGHTS%"=="" set WEIGHTS=v3a-base
depthwizard serve --data runs --weights %WEIGHTS%
goto :eof
:error
echo Setup failed; see the messages above.
pause
