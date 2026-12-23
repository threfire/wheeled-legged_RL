# HolepassLeg v2 开题报告 LaTeX 工程

主文件为 `main.tex`，采用 XeLaTeX 与 `ctexart` 排版中文。封面中的学院、专业、姓名、学号和指导教师信息留空，填写后可重新编译。

在 Windows PowerShell 中进入本目录并运行：

```powershell
./build.ps1
```

脚本使用 `latexmk -xelatex` 编译。仓库内的 PDF 输出到 `output/pdf/holepassleg_v2_proposal_revised.pdf`。单独解压工程后，PDF 输出到主文件所在目录。系统需安装 MiKTeX 或 TeX Live，并提供 XeLaTeX、latexmk 和中文字体。
