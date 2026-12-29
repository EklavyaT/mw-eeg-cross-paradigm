import sys, pickletools
globs=set(); strs=[]
with open(sys.argv[1],'rb') as f:
    for op,arg,pos in pickletools.genops(f):
        if op.name in ('GLOBAL','INST'): globs.add(arg)
        elif op.name in ('SHORT_BINUNICODE','BINUNICODE','UNICODE','BINUNICODE8'): strs.append(arg); strs=strs[-2:]
        elif op.name=='STACK_GLOBAL': globs.add(' '.join(strs[-2:]))
for g in sorted(map(str,globs)): print(g)
