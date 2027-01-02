@echo off
setlocal enabledelayedexpansion

rem Find available Python
where uv >nul 2>&1
if %ERRORLEVEL% EQU 0 (
  set "PYTHON=uv run python"
) else if exist ".venv\Scripts\python.exe" (
  set "PYTHON=.venv\Scripts\python.exe"
) else (
  set "PYTHON=python"
)

set "SPEC=scripts\csv_plot_pyinstaller.spec"

echo =============================================
echo  Building csv_plot with PyInstaller (optimized)
echo =============================================
echo Spec file: %SPEC%
echo.

echo Generating build info...
!PYTHON! scripts\generate_build_info.py
if %ERRORLEVEL% NEQ 0 (
  echo.
  echo =============================================
  echo  Build info generation failed!
  echo =============================================
  pause
  exit /b 1
)
echo.

!PYTHON! -m PyInstaller --noconfirm --clean "%SPEC%"
set "BUILD_STATUS=!ERRORLEVEL!"

rem Clean up generated build info file to avoid stale data in dev
if exist "src\_build_info.py" del /q "src\_build_info.py"

rem Post-build check: flag excluded modules still referenced in warn file.
rem (Prevents regressions like missing asyncio or PySide6.QtSvg.)
rem Save PyInstaller BUILD_STATUS before the guard overwrites ERRORLEVEL.
set "WARNFILE=build\csv_plot_pyinstaller\warn-csv_plot_pyinstaller.txt"
if !BUILD_STATUS! EQU 0 if exist "%WARNFILE%" (
  echo.
  echo =============================================
  echo  Verifying packaging config...
  echo =============================================
  !PYTHON! scripts\packaging_guard.py --spec "%SPEC%" --warn "%WARNFILE%"
  if !ERRORLEVEL! NEQ 0 (
    echo.
    echo =============================================
    echo  Packaging guard FAILED!
    echo =============================================
    set "BUILD_STATUS=1"
  )
)

if !BUILD_STATUS! EQU 0 (
  echo.
  echo =============================================
  echo  Build succeeded!
  echo  Output: dist\csv_plot\
  echo =============================================
) else (
  echo.
  echo =============================================
  echo  Build failed!
  echo =============================================
  pause
  exit /b !BUILD_STATUS!
)
