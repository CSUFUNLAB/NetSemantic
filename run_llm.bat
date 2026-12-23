@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
echo NS-3 / appdown / 1 sample. 4 summaries + 1 plan + 1 diagnosis. API charges may apply.
call run.bat --task ns3 --scale 13to16 --label appdown --limit 1 --engine llm --export
if errorlevel 1 (
    popd
    exit /b 1
)
if not defined NETSEMANTIC_NO_OPEN start "" "outputs\index.html"
popd
exit /b 0
