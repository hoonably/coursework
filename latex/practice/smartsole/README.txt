================================================================
 LaTeX Tutorial Practice Project (English)
 UAI Lab · 2026.05.21
================================================================

This zip is a LaTeX skeleton for hands-on practice using the
ACM SIGCONF format (used at MobiSys / SenSys).


----------------------------------------------------------------
[ Getting Started — Recommended Order ]
----------------------------------------------------------------

(A) Combine ACM template on Overleaf + this zip  (recommended)

   1. Log in at overleaf.com
   2. New Project -> Templates -> "ACM Conference Proceedings"
      ("Association for Computing Machinery Primary Article Template")
      Search -> Open as Template
   3. Project name:  latex-practice
   4. In the left file tree of the created project, keep files that
      the ACM template added by default (e.g. sample-base.bib, main.tex),
      and drag-and-drop files from this zip (overwrite OK):
        - main.tex                   (overwrite)
        - Feature_Table.tex
        - Figure/  folder (entire folder)
        - sections/ folder (entire folder)
        - software.bib
   5. Click [Recompile] at the top left -> success if PDF appears on the right


(B) Upload this zip to Overleaf as a whole

   * This zip does NOT include ACM's .cls / .bst / .bbx / .cbx / .dbx
     (due to license / distribution policy).
   * After creating an ACM template project on Overleaf once,
     download acmart.cls, ACM-Reference-Format.bst,
     acmauthoryear.bbx, acmauthoryear.cbx,
     acmdatamodel.dbx, acmnumeric.bbx, acmnumeric.cbx
     (7 files) and place them in this zip folder;
     then you can use New Project -> Upload Project to upload everything at once.


----------------------------------------------------------------
[ Folder Structure ]
----------------------------------------------------------------

latex-practice/
├── README.txt                ← this file
├── main.tex                  ← main entry point
├── Feature_Table.tex         ← example of a separate table file
├── Figure/                   ← figures folder
│   ├── confusionmatrix.png
│   ├── FinalSaccadDelay.png
│   ├── Study.png
│   └── userpf.png
├── sections/                 ← split by section (loaded via \input)
│   ├── Intro.tex
│   ├── Features.tex
│   ├── Study.tex
│   ├── Result.tex
│   ├── Discussion.tex
│   └── Appendix.tex
├── sample-base.bib           ← BibTeX example 1
└── software.bib              ← BibTeX example 2


----------------------------------------------------------------
[ Today's Exercises ]
----------------------------------------------------------------

Exercise 0 :  Sign up for Overleaf + create a new project with ACM template
Exercise 1 :  Add \section{Introduction} at the "TODO #1" spot in main.tex
Exercise 2 :  Verify main.tex loads sections/*.tex via \input correctly
Exercise 3 :  Fill empty paragraphs in sections/Intro.tex with your own text
Exercise 4 :  Fill caption / label in the figure block in sections/Result.tex
              and reference it from the body with \ref   (TODO #4)
Exercise 5 :  Add a BibTeX entry from Google Scholar to software.bib
              then use \cite{...} in the body   (TODO #5)


----------------------------------------------------------------
[ Common Errors ]
----------------------------------------------------------------

  Undefined control sequence       -> typo or missing package import
  File `figs/...' not found        -> check case sensitivity and path
  Citation `xxx' undefined         -> Recompile twice (bib -> main order)
  Missing $ inserted               -> used _, ^ outside math mode

  ! LaTeX Error: Option clash for package ...
    -> imported the same package twice.
       Packages that often clash with acmart: hyperref, geometry, fontenc

Questions: Slack #uai-latex
