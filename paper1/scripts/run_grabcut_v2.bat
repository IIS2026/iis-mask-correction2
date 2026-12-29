@echo off
REM GrabCut x RITM, generator v0.2 (5 px minimum click depth), frozen settings:
REM anchor none, zoom off, flip on, max 5 clicks, stop at 95%% of T fixed.
REM Run from D:\IIS\ritm-interactive-segmentation with the ritm environment active.

set IMG=datasets\GrabCut\data_GT
set GT=datasets\GrabCut\boundary_GT

echo === 1/4 Generate M0 (v0.2) ===
python make_m0.py --images %IMG% --masks %GT% --out m0_v2 || goto :error

echo === 2/4 Correction run, up to 5 clicks ===
python run_ritm.py --mode main --anchor none --zoom off --m0 m0_v2 --images %IMG% --out ritm_v2_main --qa || goto :error

echo === 3/4 Per-click ceiling (replay the same clicks from the ground truth) ===
python run_ritm.py --mode replay --zoom off --m0 m0_v2 --images %IMG% --main-run ritm_v2_main --out ritm_v2_replay || goto :error

echo === 4/4 Mask-use check (main / blank / ceiling at click 1) ===
python run_ritm.py --mode respect --anchor none --zoom off --m0 m0_v2 --images %IMG% --out ritm_v2_respect || goto :error

echo.
echo All done. Send: m0_v2\cases.csv, ritm_v2_main\results.csv, ritm_v2_replay\results.csv, ritm_v2_respect\results.csv
goto :eof

:error
echo.
echo A step failed. Copy the error message above and send it.
