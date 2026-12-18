"""Read passive data only from Tegene et al., Mendeley Data gspyzvvrhm v1 (CC BY 4.0)."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import hashlib
import re
import subprocess
import numpy as np

OUT=Path(__file__).resolve().parents[1]/"outputs"/"information-20261218-margin"
SRC=Path(__file__).resolve().parents[1]/"data"/"raw"
E=400./np.sqrt(3.)
EMF=E*np.exp(2j*np.pi*np.array([0,-1,1])/3)
HASH={"Urban":"6b664840c16c135d2ab29b2dc534bc12c578a5aeedc52fb55dbb88b400410747","Rural":"82b9c51da1352947cb8eb676de377f32f5e56165d9de9af791dfc51df1bea4fb"}
HOURS={"Rural":168,"Urban":24}


@dataclass
class Feeder:
    label:str
    kva:float
    buses:list
    parent:list
    z:np.ndarray
    powers:np.ndarray
    count:int
    has_load:np.ndarray
    switches:int
    length_km:np.ndarray|None=None

    @property
    def rated(self):
        return self.kva*1000/(3*E)


def read_data(area):
    rar=SRC/(area+".rar")
    if hashlib.sha256(rar.read_bytes()).hexdigest()!=HASH[area]:
        raise ValueError("Unexpected data archive")
    def unpack(pattern):
        return subprocess.check_output(["tar","-xOf",str(rar),area+"/"+pattern])
    lines=unpack("Master/master.dss").decode("latin1").splitlines()
    names=subprocess.check_output(["tar","-tf",str(rar)]).decode().splitlines()
    names=[Path(n).stem for n in names if n.lower().endswith(".csv")]
    buf=unpack("PQ_csv/*.csv")
    # Both version-1 archives contain fixed-size 32 byte lines, CRLF terminated.
    if len(set(names))!=len(names) or len(buf)!=32*len(names)*HOURS[area]:
        raise ValueError("Profile layout changed")
    pq=np.fromstring(buf.replace(b",",b" "),sep=" ").reshape(len(names),HOURS[area],2)
    for idx in (0,len(names)//2,len(names)-1):
        direct=unpack("PQ_csv/"+names[idx]+".csv")
        if direct!=buf[idx*32*HOURS[area]:(idx+1)*32*HOURS[area]]:
            raise ValueError("Archive order mismatch")
    profile=dict(zip(names,(pq[:,:,0]+1j*pq[:,:,1])*1000,strict=True))
    codes={}
    graph=defaultdict(list)
    roots={}
    loads=defaultdict(list)
    for i,s in enumerate(lines):
        if s.startswith("New Transformer."):
            root=s.split()[4].split(".")[0]
            rating=float(s.split("kVAs=[")[1].split()[0])
            if "XHL=4.000000" not in s or "%Rs=[0.05000000 0.05000000]" not in s:
                raise ValueError("Unexpected transformer")
            roots[root]=(s.split()[1].split(".")[1],rating)
        if s.startswith("New LineCode."):
            m=[]
            for a in lines[i+1:i+4]:
                m.append(np.fromstring(a.split("[")[1].split("]")[0].replace("|"," "),sep=" ").reshape(4,4))
            if np.max(abs(m[2])) or not np.allclose(m[0]+1j*m[1],np.diag(np.diag(m[0]+1j*m[1]))):
                raise ValueError("Unsupported shunt or mutual values")
            codes[s.split()[1].split(".")[1]]=np.diag(m[0]+1j*m[1])
        if s.startswith("New Line.") and "enable=y" in s:
            u,v=[w.split("=")[1].split(".")[0] for w in s.split()[2:4]]
            switch="switch=y" in s
            if switch:
                z=np.zeros(4,dtype=complex)
            else:
                z=codes[s.split("Linecode=")[1].split()[0]]*float(s.split("Length=")[1].split()[0])/1000
            length=0. if switch else float(s.split("Length=")[1].split()[0])/1000
            graph[u].append((v,z,switch,length))
            graph[v].append((u,z,switch,length))
        if s.startswith("New Load."):
            bus,*phase=s.split("Bus1=")[1].split()[0].split(".")
            ids=np.array(phase[:-1],int)-1
            name=s.split("Daily=")[1].split()[0]
            if phase[-1]!="4" or len(ids) not in (1,3) or name not in profile:
                raise ValueError("Unknown load")
            loads[bus].append((ids,profile[name]))
    nets=[]
    skipped=[]
    for root,(name,kva) in roots.items():
        queue=[root]
        index={root:0}
        parent=[-1]
        line=[np.zeros(4,complex)]
        switches=0
        lengths=[0.]
        edge_count=0
        for u in queue:
            for v,z,sw,length in graph[u]:
                edge_count+=1
                if v not in index:
                    parent.append(index[u])
                    index[v]=len(queue)
                    queue.append(v)
                    line.append(z)
                    lengths.append(length)
                    switches+=int(sw)
        issues=[]
        if edge_count!=2*(len(queue)-1):
            issues.append("not_tree")
        if len(set(queue)&roots.keys())!=1:
            issues.append("parallel")
        if not any(loads[u] for u in queue):
            issues.append("empty")
        if issues:
            skipped.append([name,issues])
            continue
        p=np.zeros((HOURS[area],len(queue),3),complex)
        count=0
        for u in queue:
            for ids,series in loads[u]:
                count+=1
                p[:,index[u],ids]+=series[:,None]/len(ids)
        nets.append(Feeder(area+"_"+name,kva,queue,parent,np.array(line),p,count,
                           np.array([bool(loads[u]) for u in queue]),switches,np.array(lengths)))
    return nets,skipped


