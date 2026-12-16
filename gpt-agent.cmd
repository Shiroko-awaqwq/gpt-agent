@echo off
setlocal
set "SCRIPT=%~dp0gpt_agent\__main__.py"

py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if not errorlevel 1 goto use_py
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if not errorlevel 1 goto use_python

echo gpt-agent: no Python 3.11+ interpreter found (tried py -3, python) 1>&2
exit /b 2

:use_py
py -3 "%SCRIPT%" %*
exit /b %ERRORLEVEL%

:use_python
python "%SCRIPT%" %*
exit /b %ERRORLEVEL%
