DEFAULT_CAP = 30   # voitures max sur une route

# {(depuis, vers): capacité}. Tout le reste = DEFAULT_CAP.
CAP = {
    ("c_0_0", "c_0_1"): 50,
    ("c_0_1", "c_0_0"): 10,
}

def nominal_cap(u, v):
    return CAP.get((u, v), DEFAULT_CAP)