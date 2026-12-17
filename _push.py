import os
import shutil

src = ".."
dst = "."

# copy updated sources and the new editor letter
for f in ["REVISED_Main.tex", "REVISED_Main.pdf", "REVISED_Main_FA.tex", "REVISED_Main_FA.pdf",
          "Response_to_Reviewer_A.tex", "Response_to_Reviewer_A.pdf",
          "Editor_Cover_Letter.tex", "Editor_Cover_Letter.pdf"]:
    s = os.path.join(src, f)
    if os.path.exists(s):
        shutil.copy(s, os.path.join(dst, f))
        print("copied", f)
