"""Print a static inventory of likely HD I/O sites, including legacy paths."""
import ast
from pathlib import Path
import re
import sys
import csv

root = Path(__file__).resolve().parents[1]
families = {
    'mapped': {'memmap','mmap','open_memmap'},
    'arrays': {'load','save','savez','savez_compressed','fromfile','tofile','loadtxt','savetxt'},
    'stream': {'open','read','write','read_bytes','read_text','write_text','write_bytes','pread','pwrite','fsync','flush','copy','copyfile','copytree','move','atomic','digest','sha','load_digest'},
    'metadata': {'stat','lstat','exists','is_file','is_dir','listdir','scandir','glob','rglob','iterdir','mkdir','makedirs','unlink','rename','replace','flock'},
}
native = re.compile(r'\b(fopen|open|ifstream|ofstream|fread|fwrite|mmap|read|write|fsync|stat|pread|pwrite)\s*\(')


def scan(path):
    sites = {k:set() for k in families}
    if path.suffix=='.py':
        for call in ast.walk(ast.parse(path.read_bytes())):
            if not isinstance(call,ast.Call):continue
            name = getattr(call.func,'attr',getattr(call.func,'id',''))
            for label,names in families.items():
                if name in names:sites[label].add(call.lineno)
            if any(k.arg=='mmap_mode' and not (isinstance(k.value,ast.Constant) and k.value.value is None)
                   for k in call.keywords):sites['mapped'].add(call.lineno)
    elif path.suffix in ('.cpp','.c','.h','.sh'):
        for i,line in enumerate(path.read_text().splitlines(),1):
            for op in native.findall(line.partition('//')[0]):
                sites['mapped' if op=='mmap' else 'stream'].add(i)
            if path.suffix=='.sh' and re.search(r'\b(mkdir|cp|mv|rm|cat|sha256sum)\b| -o |[<>]',line):
                sites['stream'].add(i)
    return [','.join(map(str,sorted(rows))) for rows in sites.values()]


if __name__=='__main__':
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['path',*families])
    files = list(root.glob('*.py'))+list((root/'miphys').glob('*.py'))+[root/'runtime'/line.split('  ',1)[1]
             for line in (root/'runtime/SHA256SUMS').read_text().splitlines()]
    for p in sorted(files):out.writerow([p.relative_to(root).as_posix(),*scan(p)])
