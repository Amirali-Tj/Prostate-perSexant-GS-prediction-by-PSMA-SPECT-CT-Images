import numpy as np
from pprint import pprint


def stratified_CV_split(sets , n_fold , seed=None) :
    if seed != None :
        np.random.seed(seed)
    if not isinstance(sets , list) :
        raise TypeError["grouped are not list type , please convert to list"]
    setChunk = []

    def updateList() :
        pass
    
    for set in sets :
        setArr = np.random.shuffle(np.array(set))
        setChunk.append(np.array_split(setArr , n_fold))

    for n_f in range(n_fold) :
        for set in setChunk :
            
    return folds
