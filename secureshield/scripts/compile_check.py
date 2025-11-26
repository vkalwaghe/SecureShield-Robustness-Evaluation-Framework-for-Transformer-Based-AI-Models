import py_compile
import glob
import sys

files = glob.glob('**/*.py', recursive=True)
errors = []
for f in files:
    try:
        py_compile.compile(f, doraise=True)
    except Exception as e:
        errors.append((f, repr(e)))

if not errors:
    print('ALL_OK')
    sys.exit(0)

print('SYNTAX_ERRORS_FOUND')
for f, err in errors:
    print(f"FILE: {f}\nERROR: {err}\n")
sys.exit(2)
