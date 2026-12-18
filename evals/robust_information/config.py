from evals.margin_information.feeders import read_data,HOURS,OUT as OLD,E
from evals.margin_information.capacity import model,sites
from .tube import Tube

OUT=OLD.parent/"information-20261218-robust"
RHO=(0.,.01,.05,.1)
EPS=(.0005,.002,.005)
STYLES=("remote","head")
EXCLUDED={
    "Rural_T58808","Rural_T58814","Rural_T58817","Rural_T58832","Rural_T58847",
    "Rural_T58887","Rural_T58890","Rural_T58896","Urban_T28133","Urban_T31614",
    "Urban_T31626","Urban_T31715","Urban_T37941","Urban_T38492","Urban_T39543","Urban_T40514"
}


def networks():
    for area in HOURS:
        nets,_=read_data(area)
        chosen=[n for n in nets if n.label not in EXCLUDED and 12<=n.has_load.sum()<=32][:6]
        if len(chosen)!=6:
            raise ValueError("Unexpected networks")
        yield from chosen


def windows(area):
    if area=="Rural":
        return [(0,72)]+[(72+24*k,96+24*k) for k in range(4)]
    if area=="Urban":
        return [(0,12),(12,24)]
    raise ValueError(area)
