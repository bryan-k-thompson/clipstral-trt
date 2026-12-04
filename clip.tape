# vhs clip.tape  (needs Triton running: make serve)
Output results/clip.gif
Set FontSize 14
Set Framerate 8
Set Padding 10
Set Width 960
Set Height 300
Set TypingSpeed 20ms
Type "make -s query"
Enter
Sleep 3s
Type "uv run --frozen python3 scripts/query.py 'boats in a harbour' 'un monument avec une torche'"
Enter
Sleep 3s
