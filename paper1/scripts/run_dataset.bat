@echo off
REM Full pipeline for one dataset, frozen settings (generator v0.2, anchor none, zoom off,
REM flip on, max 5 clicks, stop at 95%% of T fixed).
REM
REM Usage:  run_dataset.bat NAME IMAGE_FOLDER MASK_FOLDER [--binarize]
REM   run_dataset.bat Berkeley datasets\Berkeley\images datasets\Berkeley\masks
REM   run_dataset.bat DAVIS datasets\DAVIS\img datasets\DAVIS\gt_bin
REM
REM Outputs: m0_NAME, ritm_NAME_main, ritm_NAME_replay, ritm_NAME_respect
REM Run from D:\IIS\ritm-interactive-segmentation with the ritm environment active.

if "%~3"=="" (
  echo Usage: run_dataset.bat NAME IMAGE_FOLDER MASK_FOLDER [--binarize]
  goto :eof
)
set NAME=%~1
set IMG=%~2
set GT=%~3
set EXTRA=%~4

if not exist "%IMG%" ( echo Image folder not found: %IMG% & goto :eof )
if not exist "%GT%" ( echo Mask folder not found: %GT% & goto :eof )

echo === 1/4 %NAME%: generate M0 ===
python make_m0.py --images "%IMG%" --masks "%GT%" --out m0_%NAME% %EXTRA% || goto :error

echo === 2/4 %NAME%: correction run, up to 5 clicks ===
python run_ritm.py --mode main --anchor none --zoom off --m0 m0_%NAME% --images "%IMG%" --out ritm_%NAME%_main --qa || goto :error

echo === 3/4 %NAME%: per-click ceiling ===
python run_ritm.py --mode replay --zoom off --m0 m0_%NAME% --images "%IMG%" --main-run ritm_%NAME%_main --out ritm_%NAME%_replay --no-masks || goto :error

echo === 4/4 %NAME%: mask-use check ===
python run_ritm.py --mode respect --anchor none --zoom off --m0 m0_%NAME% --images "%IMG%" --out ritm_%NAME%_respect --no-masks || goto :error

echo.
echo All done. Send: m0_%NAME%\cases.csv, m0_%NAME%\images.csv, ritm_%NAME%_main\results.csv,
echo                 ritm_%NAME%_replay\results.csv, ritm_%NAME%_respect\results.csv
goto :eof

:error
echo.
echo A step failed. Copy the error message above and send it.
