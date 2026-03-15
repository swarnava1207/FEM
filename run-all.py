import os
import re

# take all files with test in the name
files = [f for f in os.listdir() if re.search(r'test.*\.py', f)]
print(files)
# run
for f in files:
    print(f"Running {f}...")
    os.system(f"python3 {f}")

