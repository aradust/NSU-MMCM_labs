#!/bin/bash
cd latex_report
pdflatex report.tex
pdflatex report.tex  # Двойная компиляция для правильной нумерации
echo "Отчет скомпилирован. Файл report.pdf находится в папке latex_report"
