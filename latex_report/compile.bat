@echo off
echo Компиляция LaTeX-отчета...
cd latex_report
pdflatex report.tex
pdflatex report.tex
echo.
echo Компиляция завершена!
echo Готовый отчет: latex_report/report.pdf
pause
