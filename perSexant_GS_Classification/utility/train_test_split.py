import numpy as np
from pprint import pprint

class subList(list) :
    def substitute(self , s1 , s2) :
        temp = self[s1]
        self[s1] = self[s2]
        self[s2] = temp


#----

def stratified_CV_split(sets , n_fold , shuffle=False , seed=None) :
    if seed != None :
        np.random.seed(seed)
    if not isinstance(sets , list) :
        raise TypeError["grouped are not list type , please convert to list"]
    
    setChunk = []
    folds = {}

    for set in sets :
        set = np.array(set)
        if shuffle :
            np.random.shuffle(set)
        
        setChunk.append(subList(np.array_split(set , n_fold)))

    for n_f in range(n_fold) :
        if n_f != 0 :
            for set in setChunk :
                set.substitute(n_f - 1 , -1)
        
        folds[n_f + 1] = {
            "train" : [] ,
            "test"  : []
        }

        for set in setChunk :
            # append to train set
            for subSet in set[0:n_fold - 1] :
                folds[n_f + 1]["train"].extend(subSet)
            # append to test set
            folds[n_f + 1]["test"].extend(set[n_fold - 1])
        
        
    return folds