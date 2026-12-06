"""Convierte informe.md a informe.tex (XeTeX). El .md es la fuente: editarlo ahí y regenerar.

Desde docs/informe/:
    python md_a_tex.py informe.md informe.tex
    tectonic -X compile informe.tex      # o subir informe.tex y ../../outputs/figures a Overleaf (XeLaTeX)
"""
import re
import sys
from pathlib import Path

SIMBOLOS = {
    "ε": r"$\varepsilon$", "τ": r"$\tau$", "β": r"$\beta$", "γ": r"$\gamma$", "π": r"$\pi$",
    "≈": r"$\approx$", "≤": r"$\le$", "≥": r"$\ge$", "±": r"$\pm$", "−": r"\textminus{}",
    "×": r"$\times$", "⇒": r"$\Rightarrow$", "→": r"$\to$", "·": r"$\cdot$", "∈": r"$\in$",
    "Δ": r"$\Delta$", "≠": r"$\ne$",
}


def escapar(t: str) -> str:
    t = t.replace("\\", r"\textbackslash{}")
    for a, b in [("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        t = t.replace(a, b)
    t = t.replace(r"\textbackslash\{\}", r"\textbackslash{}")
    for a, b in SIMBOLOS.items():
        t = t.replace(a, b)
    return t


def inline(t: str) -> str:
    partes = re.split(r"(`[^`]+`)", t)
    out = []
    for p in partes:
        if p.startswith("`") and p.endswith("`") and len(p) > 1:
            out.append(r"\texttt{" + escapar(p[1:-1]).replace(r"\_", r"\_\allowbreak{}") + "}")
            continue
        p = escapar(p)
        p = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", p)
        p = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", p)
        p = re.sub(r'(^|[\s(])"', r"\1``", p)
        p = p.replace('"', "''")
        out.append(p)
    return "".join(out)


def tabla(filas: list[str], titulo: str | None = None) -> str:
    celdas = [[c.strip() for c in f.strip().strip("|").split("|")] for f in filas]
    cab, sep, cuerpo = celdas[0], celdas[1], celdas[2:]
    largos = [max(len(r[i]) if i < len(r) else 0 for r in [cab] + cuerpo) for i in range(len(cab))]
    # Solo las tablas con celdas de texto largo (párrafos) se parten entre páginas; el resto son
    # bloques flotantes que LaTeX ubica enteros (longtable con flotantes pendientes desborda la página).
    ancha = max(largos) > 60
    cols = []
    for i, s in enumerate(sep):
        if ancha and largos[i] > 30:
            cols.append(r">{\raggedright\arraybackslash}X")
        else:
            cols.append("r" if s.endswith(":") and not s.startswith(":") else "l")
    lineas = []
    entorno = "xltabular" if ancha else "tabular"
    ancho = r"{\linewidth}" if ancha else ""
    encabezado = [r"\toprule", " & ".join(inline(c) for c in cab) + r" \\", r"\midrule"]
    if ancha:
        lineas.append(r"{\small")
        lineas.append(rf"\begin{{{entorno}}}{ancho}{{{''.join(cols)}}}")
        if titulo:
            lineas.append(rf"\multicolumn{{{len(cab)}}}{{@{{}}l}}{{\normalsize {titulo}}} \\[2pt]")
            lineas += encabezado + [r"\endfirsthead"]
        lineas += encabezado + [r"\endhead"]
    else:
        lineas.append(r"\begin{table}[htbp]\centering")
        if titulo:
            lineas.append(titulo + r"\par\vspace{3pt}")
        lineas.append(r"\small")
        lineas.append(rf"\begin{{{entorno}}}{ancho}{{{''.join(cols)}}}")
        lineas += encabezado
    for r in cuerpo:
        r = r + [""] * (len(cab) - len(r))
        if r[0].startswith("*") and not r[0].startswith("**") and all(not c for c in r[1:]):
            lineas.append(r"\midrule")
            lineas.append(rf"\multicolumn{{{len(cab)}}}{{l}}{{{inline(r[0])}}} \\")
            continue
        lineas.append(" & ".join(inline(c) for c in r) + r" \\")
    lineas.append(r"\bottomrule")
    lineas.append(rf"\end{{{entorno}}}")
    lineas.append("}" if ancha else r"\end{table}")
    return "\n".join(lineas)


def convertir(md: str) -> str:
    lineas = md.splitlines()
    out, parrafo, lista = [], [], None
    titulo = autores = curso = ""

    def cerrar_parrafo():
        nonlocal parrafo
        if parrafo:
            out.append(inline(" ".join(parrafo)) + "\n")
            parrafo = []

    def cerrar_lista():
        nonlocal lista
        if lista:
            out.append(r"\end{" + lista + "}\n")
            lista = None

    i = 0
    while i < len(lineas):
        l = lineas[i]
        if l.startswith("# "):
            titulo = l[2:].strip()
        elif l.startswith("**I404"):
            curso = l.strip().strip("*")
        elif l.startswith("Martin Bianchi"):
            autores = l.strip()
        elif l.startswith("## ") or l.startswith("### "):
            cerrar_parrafo(); cerrar_lista()
            nivel = "section" if l.startswith("## ") else "subsection"
            texto = l.lstrip("#").strip()
            m = re.match(r"^\d+(\.\d+)?\.?\s+(.*)$", texto)
            if m:
                out.append(rf"\{nivel}{{{inline(m.group(2))}}}" + "\n")
            else:
                if texto.startswith("Referencias"):
                    out.append(r"\clearpage" + "\n")
                out.append(rf"\{nivel}*{{{inline(texto)}}}" + "\n")
                if texto.startswith("Referencias"):
                    out.append(r"\raggedright" + "\n")
        elif l.startswith("|"):
            cerrar_parrafo(); cerrar_lista()
            titulo_tabla = None
            if out and out[-1].startswith(r"\textbf{Tabla"):
                titulo_tabla = out.pop().strip()
            filas = []
            while i < len(lineas) and lineas[i].startswith("|"):
                filas.append(lineas[i]); i += 1
            out.append(tabla(filas, titulo_tabla) + "\n")
            continue
        elif l.startswith("!["):
            cerrar_parrafo(); cerrar_lista()
            m = re.match(r"!\[(.*)\]\((.*)\)", l)
            ruta = m.group(2).replace("../../", "../../")
            out.append("\\begin{figure}[htbp]\\centering\n"
                       f"\\includegraphics[width=\\linewidth,height=0.22\\textheight,keepaspectratio]{{{ruta}}}\n"
                       f"\\caption{{{inline(m.group(1))}}}\n\\end{{figure}}\n")
        elif re.match(r"^\s*- ", l) or re.match(r"^\s*\d+\. ", l):
            cerrar_parrafo()
            tipo = "itemize" if l.lstrip().startswith("- ") else "enumerate"
            if lista != tipo:
                cerrar_lista(); out.append(r"\begin{" + tipo + "}\n"); lista = tipo
            item = re.sub(r"^\s*(- |\d+\. )", "", l)
            i += 1
            while i < len(lineas) and lineas[i].startswith("  ") and lineas[i].strip() and not re.match(r"^\s*(- |\d+\. )", lineas[i]):
                item += " " + lineas[i].strip(); i += 1
            out.append(r"\item " + inline(item) + "\n")
            continue
        elif not l.strip():
            cerrar_parrafo(); cerrar_lista()
        else:
            cerrar_lista()
            parrafo.append(l.strip())
        i += 1
    cerrar_parrafo(); cerrar_lista()
    cuerpo = "\n".join(out)
    return PREAMBULO.replace("@TITULO@", inline(titulo)).replace("@CURSO@", inline(curso)).replace(
        "@AUTORES@", inline(autores.split(" — ")[0])).replace("@CODIGO@", autores.split("Código: ")[-1]) + cuerpo + "\n\\end{document}\n"


PREAMBULO = r"""\documentclass[11pt,a4paper]{article}
\usepackage{fontspec}
\setmainfont{texgyretermes}[Extension=.otf, UprightFont=*-regular, BoldFont=*-bold, ItalicFont=*-italic, BoldItalicFont=*-bolditalic]
\usepackage[spanish,es-noshorthands,es-nodecimaldot]{babel}
\usepackage[margin=2cm]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{xltabular}
\usepackage{array}
\usepackage{amsmath}
\usepackage{caption}
\usepackage{titlesec}
\usepackage{enumitem}
\usepackage{float}
\usepackage[hidelinks]{hyperref}

\titlespacing*{\section}{0pt}{8pt}{3pt}
\titlespacing*{\subsection}{0pt}{6pt}{2pt}
\titleformat{\section}{\normalfont\large\bfseries}{\thesection.}{0.5em}{}
\titleformat{\subsection}{\normalfont\normalsize\bfseries}{\thesubsection}{0.5em}{}
\captionsetup{font=small,labelfont=bf,skip=2pt}
\setlist{nosep,leftmargin=*}
\setlength{\parskip}{3pt}
\setlength{\parindent}{0pt}
\renewcommand{\arraystretch}{1.1}
\setlength{\emergencystretch}{2em}
\hyphenation{arXiv}
\renewcommand{\topfraction}{0.85}
\renewcommand{\bottomfraction}{0.7}
\renewcommand{\textfraction}{0.1}
\renewcommand{\floatpagefraction}{0.8}
\setcounter{topnumber}{3}
\setcounter{totalnumber}{4}

\title{\vspace{-1.5cm}\Large\bfseries @TITULO@}
\author{@CURSO@\\ @AUTORES@\\ \small Código: \url{https://@CODIGO@}}
\date{\vspace{-0.8cm}}

\begin{document}
\maketitle

"""

if __name__ == "__main__":
    Path(sys.argv[2]).write_text(convertir(Path(sys.argv[1]).read_text()))
